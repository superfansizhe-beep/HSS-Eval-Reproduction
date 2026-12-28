"""视频整段直喂管线：用 connector__matrix__videos_understand 替代「抽 4 帧」。

背景（Step13 实测）：
  抽帧口径的问题不在于「帧数不够」，而在于 describe_images 是**逐图独立作答**的
  —— 同一个 prompt 分别问 4 张帧，得到 4 段互相矛盾的回答，再被拼成一段交给老师。
  实测案例 6a98a989e87c74c5c6827d8c：
    4 帧版 → "Yes 底边" / "No" / "Yes 右边" / "No" 四段拼接 → 老师判错
    整段版 → 一段连贯回答，明确说"无法从任何边缘逸出" → 命中 rubric

  videos_understand 直接接受视频文件，模型看到的是连续画面，与 HSS 论文口径对齐。

约束：
  - upload_temp_url 单文件上限 100MB（实测 145MB 直接报错）。超限视频用 ffmpeg
    压到 100MB 以内（保分辨率 1280 / CRF 30，实测 145MB→17.5MB，8 秒）。
  - videos_understand 单次最多 10 条 video_info，可批量提交。

用法:
  python3 13_视频整段.py --teacher "https://api.deepseek.com/v1|key|deepseek-flash" \\
                          --tasks all [--attempts 3] [--run-id vid1] [--batch 5]

断点续跑：同 --run-id 已完成的 (task_id, attempt) 自动跳过，逐题落盘 jsonl。
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
DATA_ROOT = Path(__file__).resolve().parent / "数据集"
CACHE = ROOT / ".vidcache"          # 压缩后的视频 + 上传 URL 缓存
UPLOAD_LIMIT = 100 * 1024 * 1024    # upload_temp_url 硬上限（实测）
UPLOAD_SAFE = 95 * 1024 * 1024     # 留余量
# videos_understand 服务端的实际上限比上传限制低得多：实测 47MB 的 vp9、
# 96MB 的 h264、220MB 的 h264 全部稳定报 "video analysis failed"；
# 转成 h264 / ≤640 宽 / ≤10fps / 小体积后同一批视频全部可分析。
# 因此对所有超过该体积的视频统一转码，而不是只处理超过上传上限的。
ANALYZE_SIZE_LIMIT = 25 * 1024 * 1024
VIDEO_BATCH = 5                    # 单次 videos_understand 的视频条数（上限 10）
IMAGE_BATCH = 8                    # 单次 describe_images 的图片题条数
VISION_TIMEOUT = 900
VISION_RETRY = 2


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m01 = _load("m01", "01_货单-第5步pass_at_1.py")
m08 = _load("m08", "08_两步_提取与提示词.py")
m09 = _load("m09", "09_自动阅卷.py")
m12 = _load("m12", "12_全量跑批.py")


# ---------- 视频准备 ----------

def _transcode(src: Path, dst: Path, width: int, fps: int, crf: int,
               maxrate: str) -> bool:
    """压视频到指定参数。成功返回 True。"""
    vf = (f"fps={fps},scale='min({width},iw)':-2")
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src),
           "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
           "-maxrate", maxrate, "-bufsize", "4000k",
           "-c:a", "aac", "-b:a", "48k", "-movflags", "+faststart", str(dst)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return False
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def prepare_video(task: dict) -> Path:
    """返回可上传、可被分析的视频路径。

    两道坎：
      1. upload_temp_url 单文件硬上限 100MB；
      2. videos_understand 服务端对大体积/非 h264 编码的视频稳定失败
         （报 "video analysis failed: request failed"）。
    实测把视频统一压成 h264 / ≤640 宽 / ≤10fps / ≤25MB 之后，
    原先稳定失败的 5 个视频有 4 个恢复正常分析。
    媒体缺失时抛异常，由调用方记为该题失败。
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    src = Path(task["media_path"])
    if not src.exists():
        raise ValueError(f"媒体文件缺失: {src}")
    size = src.stat().st_size
    dst = CACHE / f"v_{task['task_id']}.mp4"
    if dst.exists() and dst.stat().st_size <= ANALYZE_SIZE_LIMIT:
        return dst
    if size <= ANALYZE_SIZE_LIMIT:
        return src
    # 体积超标：按时长选档（短片保分辨率、长片降帧率），体积仍超标则继续降
    dur = _probe_duration(src)
    if dur <= 60:
        ladder = [(1280, 10, 30, "2000k"), (960, 8, 30, "1200k"),
                  (640, 8, 30, "800k")]
    elif dur <= 300:
        ladder = [(1280, 8, 30, "1500k"), (960, 6, 30, "1000k"),
                  (640, 5, 30, "700k")]
    else:
        ladder = [(960, 6, 30, "1200k"), (640, 5, 30, "900k"),
                  (480, 5, 32, "600k"), (320, 3, 34, "400k")]
    for width, fps, crf, maxrate in ladder:
        if not _transcode(src, dst, width, fps, crf, maxrate):
            continue
        if dst.stat().st_size <= ANALYZE_SIZE_LIMIT:
            print(f"    转码 {size/1e6:.0f}MB → {dst.stat().st_size/1e6:.1f}MB "
                  f"(w={width} fps={fps} crf={crf})", flush=True)
            return dst
    raise ValueError(f"转码后仍超过分析体积上限: {src}")


def _probe_duration(src: Path) -> float:
    """取视频时长（秒）。取不到按 0 处理。"""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(src)],
            capture_output=True, text=True, timeout=60)
        return float(r.stdout.strip() or 0)
    except Exception:
        return 0.0


def upload_video(path: Path) -> str:
    """上传视频返回临时 URL（带本地缓存）。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = f"v_{path.stat().st_size}_{abs(hash(str(path))) % (10 ** 12)}"
    cached = CACHE / f"{key}.url"
    if cached.exists():
        url = cached.read_text().strip()
        if url:
            return url
    out = m12._sh(["mcode-tools", "upload_temp_url", str(path)], timeout=900)
    url = json.loads(out)["temp_url"]
    cached.write_text(url)
    return url


# ---------- connector 调用 ----------

def videos_understand(items: list) -> list:
    """整段视频问答（带重试）。items: [{"url":..., "prompt":...}, ...]

    connector 对单条失败会返回 success=False（不是整批报错），所以批量结果里
    失败的条目要单独重试，否则一次瞬时故障就会把整道题判为失败。
    """
    args = json.dumps({"video_info": items}, ensure_ascii=False)
    last = ""
    results = []
    for i in range(VISION_RETRY):
        try:
            out = m12._sh(["mcode-tools", "connector", "call",
                           "connector__matrix__videos_understand", "--args", args],
                          timeout=VISION_TIMEOUT)
            data = json.loads(out)
            if data.get("code") != 0:
                raise RuntimeError(f"connector 返回错误: {str(data)[:200]}")
            results = data.get("results", [])
            break
        except TimeoutError as e:
            last = str(e)
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:180]}"
        if i < VISION_RETRY - 1:
            time.sleep(5)
    else:
        raise RuntimeError(last)

    # 单条失败 → 单独重试
    for idx, r in enumerate(results):
        if r.get("success") and (r.get("description") or "").strip():
            continue
        one = [items[idx]]
        for j in range(VISION_RETRY):
            try:
                out = m12._sh(["mcode-tools", "connector", "call",
                               "connector__matrix__videos_understand",
                               "--args", json.dumps({"video_info": one}, ensure_ascii=False)],
                              timeout=VISION_TIMEOUT)
                d1 = json.loads(out)
                if d1.get("code") == 0 and d1.get("results"):
                    results[idx] = d1["results"][0]
                    break
            except Exception:
                pass
            if j < VISION_RETRY - 1:
                time.sleep(5)
    return results


def image_answer(task: dict) -> str:
    """图片题：单图送 describe_images。"""
    files = m12.prepare_media(task)
    q = f"{m08.media_preamble(task)}\n\n{task['prompt']}"
    items = [{"url": m12.upload_temp_url(f), "prompt": q} for f in files]
    parts = [r.get("description", "") for r in m12.describe_images(items) if r.get("success")]
    return "\n".join(parts).strip()


def video_answer(task: dict) -> str:
    """视频题：整段视频送 videos_understand。

    论文附录 C.6 的原生视频前导会要求模型「跨时间推理动作与事件顺序」，
    不能只送裸题面。
    """
    q = f"{m08.media_preamble(task)}\n\n{task['prompt']}"
    url = upload_video(prepare_video(task))
    results = videos_understand([{"url": url, "prompt": q}])
    parts = [r.get("description", "") for r in results if r.get("success")]
    return "\n".join(parts).strip()


# ---------- 判分 ----------

def judge(teacher_cfg, task: dict, answer: str, attempt: int = 1) -> dict:
    """老师判分，返回一条结果记录。"""
    jtext, jerr = m12.call_teacher(
        teacher_cfg, m08.build_prompts(task, answer)["teacher"], temperature=0.0)
    met = m09.parse_judge(jtext) if not jerr else None
    detail = m09.parse_judge_detail(jtext) if not jerr else None
    ok = m01.attempt_ok(
        {"error": jerr or ("judge_parse_failed" if met is None else None),
         "criteria": [{"id": k, "met": v["met"],
                       "justification": v["justification"]}
                      for k, v in (detail or {}).items()]},
        task["rubric"])
    return {"task_id": task["task_id"], "attempt": attempt, "answer": answer,
            "error": jerr, "met": met,
            "justification": {k: v["justification"] for k, v in (detail or {}).items()},
            "ok": ok}


# ---------- 主流程 ----------

def _mark_video_meta(tasks):
    """给视频任务补 duration / native_video，供论文口径的媒体前导使用。"""
    for t in tasks:
        if t["media_type"] == "video":
            src = Path(t["media_path"])
            t["native_video"] = True
            t["duration"] = _probe_duration(src) if src.exists() else None
    return tasks


def run(teacher_cfg, tasks, run_id, attempts=1, batch=VIDEO_BATCH, log_every=5):
    """跑批。A_i = attempts 次作答（论文主表 A_i=3，扫描实验 A_i=1）。

    pass@1 口径（论文附录 C.4 式 3）：
        pass@1 = (1/n) * Σ_i (1/A_i) * Σ_a c_i^a
    即每次作答算一条 attempt，全部 attempt 正确才算这题对；
    题与题之间等权。失败/解析错误的 attempt 记为未通过（attempt_ok 契约）。
    """
    out_dir = ROOT / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "judge_results.jsonl"

    done = set()
    err_counts = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("error"):
                    # 失败记录可重跑（代理瞬时失效等），但同一题最多重跑 MAX_TASK_RETRIES 次
                    err_counts[r["task_id"]] = err_counts.get(r["task_id"], 0) + 1
                else:
                    done.add((r["task_id"], r["attempt"]))

    vids = [t for t in tasks if t["media_type"] == "video"]
    imgs = [t for t in tasks if t["media_type"] != "video"]
    _mark_video_meta(tasks)
    total_records = len(tasks) * attempts
    have = sum(1 for t in tasks for a in range(1, attempts + 1) if (t["task_id"], a) in done)
    print(f"共 {len(tasks)} 题，每题 {attempts} 次作答（应落盘 {total_records} 条，"
          f"已完成 {have}）；视频 {len(vids)} / 图片 {len(imgs)}；"
          f"失败待重跑 {sum(1 for v in err_counts.values() if v < m12.MAX_TASK_RETRIES)} 题",
          flush=True)

    t_start = time.time()
    n_done = 0

    def save(rec):
        with log_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    for a in range(1, attempts + 1):
        # ---- 视频：批量提交整段视频 ----
        for s in range(0, len(vids), batch):
            chunk = [t for t in vids[s:s + batch]
                     if (t["task_id"], a) not in done
                     and err_counts.get(t["task_id"], 0) < m12.MAX_TASK_RETRIES]
            if not chunk:
                continue
            items, ok_tasks = [], []
            for t in chunk:
                try:
                    if t.get("media_error"):
                        raise ValueError(f"media: {t['media_error']}")
                    q = f"{m08.media_preamble(t)}\n\n{t['prompt']}"
                    url = upload_video(prepare_video(t))
                    items.append({"url": url, "prompt": q})
                    ok_tasks.append(t)
                except Exception as e:
                    rec = {"task_id": t["task_id"], "attempt": a, "answer": None,
                           "error": f"student:{type(e).__name__}: {str(e)[:150]}",
                           "met": None, "ok": False}
                    save(rec)
                    print(f"  [{t['task_id'][:12]}#{a}] 学生失败: {rec['error']}", flush=True)
                    n_done += 1
            if not items:
                continue

            t0 = time.time()
            try:
                results = videos_understand(items)
            except Exception as e:
                print(f"  批量视频调用失败: {e}", flush=True)
                results = []
                # 整批失败：逐题记失败，否则这些题会被静默丢掉
                # （实测代理瞬时失效会让一整批 5 条全部消失）
                for t in ok_tasks:
                    rec = {"task_id": t["task_id"], "attempt": a, "answer": None,
                           "error": f"student:batch_failed: {str(e)[:150]}",
                           "met": None, "ok": False}
                    save(rec)
                    print(f"  [{t['task_id'][:12]}#{a}] 批次失败", flush=True)
                    n_done += 1
                ok_tasks = []
            print(f"  [视频批次 a={a} {s//batch+1}/{(len(vids)+batch-1)//batch}] "
                  f"{len(items)} 条 用时{time.time()-t0:.0f}s", flush=True)

            for t, r in zip(ok_tasks, results):
                ans = (r.get("description") or "").strip() if r.get("success") else ""
                if not ans:
                    rec = {"task_id": t["task_id"], "attempt": a, "answer": None,
                           "error": f"student:{r.get('error') or 'empty_answer'}",
                           "met": None, "ok": False}
                    save(rec)
                    print(f"  [{t['task_id'][:12]}#{a}] 学生失败: {rec['error']}", flush=True)
                    n_done += 1
                    continue
                rec = judge(teacher_cfg, t, ans, attempt=a)
                save(rec)
                n_met = sum((rec.get("met") or {}).values())
                print(f"  [{t['task_id'][:12]}#{a}] ok={rec['ok']} "
                      f"criteria={n_met}/{len(t['rubric'])}", flush=True)
                n_done += 1

            el = time.time() - t_start
            print(f"  — 进度 {n_done}/{total_records}  用时{el/60:.1f}min", flush=True)

        # ---- 图片：批量（每张图带自己的 prompt，一次调用多题）----
        for s in range(0, len(imgs), IMAGE_BATCH):
            chunk = [t for t in imgs[s:s + IMAGE_BATCH]
                     if (t["task_id"], a) not in done
                     and err_counts.get(t["task_id"], 0) < m12.MAX_TASK_RETRIES]
            if not chunk:
                continue
            items, ok_tasks = [], []
            for t in chunk:
                try:
                    if t.get("media_error"):
                        raise ValueError(f"media: {t['media_error']}")
                    files = m12.prepare_media(t)
                    q = f"{m08.media_preamble(t)}\n\n{t['prompt']}"
                    items.append({"url": m12.upload_temp_url(files[0]), "prompt": q})
                    ok_tasks.append(t)
                except Exception as e:
                    rec = {"task_id": t["task_id"], "attempt": a, "answer": None,
                           "error": f"student:{type(e).__name__}: {str(e)[:150]}",
                           "met": None, "ok": False}
                    save(rec)
                    print(f"  [{t['task_id'][:12]}#{a}] 学生失败: {rec['error']}", flush=True)
                    n_done += 1
            if not items:
                continue

            t0 = time.time()
            try:
                results = m12.describe_images(items)
            except Exception as e:
                print(f"  批量图片调用失败: {e}", flush=True)
                results = []
                for t in ok_tasks:
                    rec = {"task_id": t["task_id"], "attempt": a, "answer": None,
                           "error": f"student:batch_failed: {str(e)[:150]}",
                           "met": None, "ok": False}
                    save(rec)
                    print(f"  [{t['task_id'][:12]}#{a}] 批次失败", flush=True)
                    n_done += 1
                ok_tasks = []
            print(f"  [图片批次 a={a} {s//IMAGE_BATCH+1}/{(len(imgs)+IMAGE_BATCH-1)//IMAGE_BATCH}] "
                  f"{len(items)} 条 用时{time.time()-t0:.0f}s", flush=True)

            for t, r in zip(ok_tasks, results):
                ans = (r.get("description") or "").strip() if r.get("success") else ""
                if not ans:
                    rec = {"task_id": t["task_id"], "attempt": a, "answer": None,
                           "error": f"student:{r.get('error') or 'empty_answer'}",
                           "met": None, "ok": False}
                    save(rec)
                    print(f"  [{t['task_id'][:12]}#{a}] 学生失败: {rec['error']}", flush=True)
                    n_done += 1
                    continue
                rec = judge(teacher_cfg, t, ans, attempt=a)
                save(rec)
                n_met = sum((rec.get("met") or {}).values())
                print(f"  [{t['task_id'][:12]}#{a}] ok={rec['ok']} "
                      f"criteria={n_met}/{len(t['rubric'])}", flush=True)
                n_done += 1

            el = time.time() - t_start
            print(f"  — 进度 {n_done}/{total_records}  用时{el/60:.1f}min", flush=True)

    return tasks, log_path, out_dir


def build_report(tasks, log_path, out_dir, teacher_cfg, attempts, run_id):
    hist = {}
    for line in log_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            hist.setdefault(r["task_id"], []).append(r["ok"])
    student = ("(connector: matrix__videos_understand/describe_images)", "", "MiniMax")
    return m09.write_report(tasks, hist, student, teacher_cfg, attempts,
                            run_id, log_path, out_dir)


def main():
    ap = argparse.ArgumentParser(description="视频整段直喂跑批")
    ap.add_argument("--teacher", required=True, help="base_url|api_key|model")
    ap.add_argument("--tasks", default="all", help="题号(逗号分隔) 或 all")
    ap.add_argument("--attempts", type=int, default=3,
                    help="每题作答次数 A_i（论文主表=3，扫描实验=1）")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--batch", type=int, default=VIDEO_BATCH)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    m12._ensure_proxy_env()
    teacher = tuple(args.teacher.split("|"))
    if len(teacher) != 3:
        print("老师格式: base_url|api_key|model")
        sys.exit(2)

    task_ids = [] if args.tasks == "all" else \
        [x.strip() for x in args.tasks.split(",") if x.strip()]
    tasks = m08.extract_tasks(DATA_ROOT, task_ids)
    if args.limit > 0:
        tasks = tasks[:args.limit]

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    tasks, log_path, out_dir = run(teacher, tasks, run_id,
                               attempts=args.attempts, batch=args.batch)
    report, total = build_report(tasks, log_path, out_dir, teacher,
                                 args.attempts, run_id)
    print(f"\n总 pass@1 = {total:.3f}  报告: {report}")


if __name__ == "__main__":
    main()
