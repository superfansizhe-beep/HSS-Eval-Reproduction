"""全量跑批（MiniMax 订阅积分通路）：学生走 mcode-tools connector，老师走 HTTP API。

与 09_自动阅卷.py 的区别：
  - 学生模型通过 `mcode-tools connector call connector__matrix__describe_images`
    调用（走 MiniMax Code 订阅积分，无需 API 余额）
  - 老师模型仍走标准 OpenAI 兼容 HTTP 端点（如 DeepSeek）
  - 图片/帧需先上传到临时 URL，describe_images 不接受本地路径或 base64

用法:
  python3 12_全量跑批.py --teacher "https://api.deepseek.com/v1|key|deepseek-flash" \\
                         --tasks all [--attempts 3] [--run-id full1] [--limit 20]

断点续跑：同 --run-id 的已完成 (task_id, attempt) 自动跳过，逐题落盘 jsonl。
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import importlib.util

ROOT = Path(__file__).parent
CACHE = ROOT / ".imgcache"          # 压缩后的图片 + 上传 URL 缓存
UPLOAD_TTL = 3600
_PROXY_ENV = {"done": False, "proxy": None}   # mcode-tools 专用代理，不污染本进程


def _ensure_proxy_env():
    """为 mcode-tools 子进程准备它认可的 HTTP/HTTPS 代理。

    macOS 系统代理常配为 SOCKS5（127.0.0.1:18086），而 mcode-tools 只接受
    HTTP/HTTPS 形式的代理 URL，否则报 "Invalid system proxy" 且所有调用失败。
    同一端口通常同时接受 HTTP 代理协议，因此把 SOCKS 端口转写成 http:// 形式。

    代理变量只注入到 mcode-tools 子进程（见 _sh），不污染本进程的 httpx：
    实测 DeepSeek 端点走该代理会返回 "illegal request line"。
    """
    if _PROXY_ENV.get("done"):
        return _PROXY_ENV["proxy"]
    _PROXY_ENV["done"] = True
    socks = None
    try:
        out = subprocess.run(["scutil", "--proxy"], capture_output=True,
                             text=True, timeout=10).stdout
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("SOCKSProxy"):
                socks = line.split(":", 1)[1].strip()
            elif line.startswith("SOCKSPort") and socks:
                proxy = f"http://{socks}:{line.split(':', 1)[1].strip()}"
                _PROXY_ENV["proxy"] = proxy
                print(f"[代理] 系统为 SOCKS5，mcode-tools 使用 HTTP 代理: {proxy}")
                return proxy
    except Exception:
        pass
    # 兜底：探测常见本地代理端口
    for port in (18086, 7890, 7897, 1087, 8080):
        try:
            s = subprocess.run(["nc", "-z", "-w", "1", "127.0.0.1", str(port)],
                               capture_output=True, timeout=3)
            if s.returncode == 0:
                proxy = f"http://127.0.0.1:{port}"
                _PROXY_ENV["proxy"] = proxy
                print(f"[代理] 探测到本地代理端口，mcode-tools 使用: {proxy}")
                return proxy
        except Exception:
            continue
    _PROXY_ENV["proxy"] = None
    return None


def _mcode_env() -> dict:
    """mcode-tools 子进程专用环境：注入 HTTP 代理，但不污染其他调用方。"""
    env = dict(os.environ)
    proxy = _PROXY_ENV.get("proxy")
    if proxy:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env[k] = proxy
    else:
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            env.pop(k, None)
    return env


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m01 = _load("m01", "01_货单-第5步pass_at_1.py")
m08 = _load("m08", "08_两步_提取与提示词.py")
m09 = _load("m09", "09_自动阅卷.py")

RETRY = 3
TIMEOUT = 300
# describe_images 单次调用上限（秒）。实测推理型题目最慢约 3 分 12 秒，
# 复杂题可能到 5-6 分钟；超时按失败处理并继续下一题，避免单题阻塞整批。
VISION_TIMEOUT = 420
# 视觉调用失败时的重试次数（网络抖动/偶发挂起/代理瞬时失效）
VISION_RETRY = 4
# 单题失败后的最大重跑次数（换 run-id 续跑时用）
MAX_TASK_RETRIES = 3


# ---------- connector 调用 ----------

def _sh(cmd: list, timeout: int = TIMEOUT) -> str:
    """执行命令并返回 stdout；失败抛异常。

    使用 _mcode_env()：只给 mcode-tools 子进程注入它需要的 HTTP 代理，
    不影响本进程其它 HTTP 调用（老师端 DeepSeek 走代理会协议报错）。
    """
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env=_mcode_env())
    except subprocess.TimeoutExpired:
        raise TimeoutError(f"命令超时({timeout}s): {cmd[1] if len(cmd) > 1 else cmd[0]}")
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[1] if len(cmd) > 1 else cmd[0]} 失败: "
                           f"{(r.stderr or r.stdout)[:200]}")
    return r.stdout


def upload_temp_url(path: Path) -> str:
    """上传本地图片，返回可抓取的 HTTPS 临时 URL（带本地缓存）。

    带重试：实测本地代理（系统 SOCKS5 转写来的 HTTP 端口）会瞬时失效，
    mcode-tools 此时报 "Invalid system proxy"；该错误是瞬时的，重试即可恢复。
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    key = f"{path.stat().st_size}_{abs(hash(str(path))) % (10 ** 12)}"
    cached = CACHE / f"{key}.url"
    if cached.exists():
        url = cached.read_text().strip()
        if url:
            return url
    last = ""
    for i in range(3):
        try:
            out = _sh(["mcode-tools", "upload_temp_url", str(path)], timeout=120)
            url = json.loads(out)["temp_url"]
            cached.write_text(url)
            return url
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:150]}"
            if i < 2:
                # 代理瞬时失效：多等一会儿再试
                time.sleep(5 * (2 ** i))
    raise RuntimeError(last)


def describe_images(items: list) -> list:
    """调用 connector 视觉问答（带重试）。

    items: [{"url":..., "prompt":...}, ...]
    返回 [{"success":bool, "description":str}, ...]

    实测代理瞬时失效会报 "Invalid system proxy"，属可重试错误，
    因此重试次数给到 4 次、退避拉长。
    """
    args = json.dumps({"image_info": items}, ensure_ascii=False)
    last = ""
    for i in range(VISION_RETRY):
        try:
            out = _sh(["mcode-tools", "connector", "call",
                       "connector__matrix__describe_images", "--args", args],
                      timeout=VISION_TIMEOUT)
            data = json.loads(out)
            if data.get("code") != 0:
                raise RuntimeError(f"connector 返回错误: {str(data)[:200]}")
            return data.get("results", [])
        except TimeoutError as e:
            last = str(e)
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:180]}"
        if i < VISION_RETRY - 1:
            time.sleep(5 * (2 ** i))
    raise RuntimeError(last)


# ---------- 老师模型（HTTP） ----------

def call_teacher(cfg, content: str, temperature: float = 0.0,
                 max_tokens: int = 2048):
    """OpenAI 兼容 chat/completions，用于判分。返回 (text, error)。"""
    base, key, model = cfg
    body = {"model": model, "temperature": temperature,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": content}]}
    last = ""
    for i in range(RETRY):
        try:
            # 老师端直连：走本地代理会返回 "illegal request line"
            with httpx.Client(timeout=120, trust_env=False) as client:
                r = client.post(f"{base.rstrip('/')}/chat/completions", json=body,
                                headers={"Authorization": f"Bearer {key}"})
            if r.status_code == 200:
                text = r.json()["choices"][0]["message"]["content"]
                if text and text.strip():
                    return text, None
                last = "empty_response: 模型返回空正文"
                continue
            last = f"HTTP {r.status_code}: {r.text[:150]}"
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:120]}"
        time.sleep(2 ** i)
    return None, last


# ---------- 学生作答 ----------

def prepare_media(task: dict) -> list:
    """把题目的媒体转成可上传的本地图片文件列表。

    媒体损坏时抛出异常，由调用方记为该题失败。
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    if task["media_type"] == "image":
        from PIL import Image
        src = Path(task["media_path"])
        if not src.exists():
            raise ValueError(f"媒体文件缺失: {src}")
        img = Image.open(src)
        if max(img.size) > m08.MAX_IMG_PX:
            img.thumbnail((m08.MAX_IMG_PX, m08.MAX_IMG_PX))
        dst = CACHE / f"img_{task['task_id']}.jpg"
        if not dst.exists():
            img.convert("RGB").save(dst, quality=85)
        return [dst]
    # 视频：4 帧（m08 已校验媒体完整性并做短窗口退化处理）
    frames = [Path(f) for f in task["frames"]]
    if not frames:
        raise ValueError(f"视频抽帧为空: {task['media_path']}")
    return frames


def student_answer(task: dict) -> str:
    """学生模型作答。图片题送1张，视频题送4帧并说明是抽帧画面。

    媒体前导按论文附录 C.6：图片「An image is attached.」，
    视频「按 fps 均匀抽帧，帧带时间戳，按连续视频推理」。
    """
    files = prepare_media(task)
    q = f"{m08.media_preamble(task)}\n\n{task['prompt']}"
    items = []
    for f in files:
        url = upload_temp_url(f)
        items.append({"url": url, "prompt": q})
    results = describe_images(items)
    parts = []
    for r in results:
        if r.get("success"):
            parts.append(r.get("description", ""))
    return "\n".join(parts).strip()


# ---------- 主流程 ----------

def run(teacher_cfg, tasks, attempts, run_id, log_every=5):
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

    print(f"提取 {len(tasks)} 题，每题 {attempts} 次；已完成 {len(done)} 条跳过，"
          f"待重跑失败题 {sum(1 for v in err_counts.values() if v < MAX_TASK_RETRIES)} 道",
          flush=True)

    t_start = time.time()
    for idx, t in enumerate(tasks, 1):
        for a in range(1, attempts + 1):
            if (t["task_id"], a) in done:
                continue
            if err_counts.get(t["task_id"], 0) >= MAX_TASK_RETRIES:
                continue
            t0 = time.time()
            try:
                if t.get("media_error"):
                    raise ValueError(f"media: {t['media_error']}")
                ans = student_answer(t)
            except Exception as e:
                ans, serr = "", f"student:{type(e).__name__}: {str(e)[:150]}"
            else:
                serr = None
            if serr or not ans.strip():
                reason = serr or "empty_answer"
                print(f"  [{t['task_id'][:12]}#{a}] 学生失败: {reason}", flush=True)
                record = {"task_id": t["task_id"], "attempt": a, "answer": None,
                          "error": reason, "met": None, "ok": False}
            else:
                jtext, jerr = call_teacher(
                    teacher_cfg, m08.build_prompts(t, ans)["teacher"], temperature=0.0)
                met = m09.parse_judge(jtext) if not jerr else None
                detail = m09.parse_judge_detail(jtext) if not jerr else None
                ok = m01.attempt_ok(
                    {"error": jerr or ("judge_parse_failed" if met is None else None),
                     "criteria": [{"id": k, "met": v["met"],
                                   "justification": v["justification"]}
                                  for k, v in (detail or {}).items()]},
                    t["rubric"])
                record = {"task_id": t["task_id"], "attempt": a, "answer": ans,
                          "error": jerr, "met": met,
                          "justification": {k: v["justification"]
                                            for k, v in (detail or {}).items()},
                          "ok": ok}
                n_met = sum((met or {}).values())
                print(f"  [{t['task_id'][:12]}#{a}] ok={ok} "
                      f"criteria={n_met}/{len(t['rubric'])} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            with log_path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if idx % log_every == 0 or idx == len(tasks):
                el = time.time() - t_start
                rate = el / idx
                eta = (len(tasks) - idx) * rate
                print(f"  — 进度 {idx}/{len(tasks)}  用时{el/60:.1f}min  "
                      f"预计剩余{eta/60:.1f}min", flush=True)
    return tasks, log_path, out_dir


def build_report(tasks, log_path, out_dir, teacher_cfg, attempts, run_id):
    """复用 09 的 write_report（读 jsonl 汇总）。"""
    hist = {}
    for line in log_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            hist.setdefault(r["task_id"], []).append(r["ok"])
    student = ("(connector: matrix__describe_images)", "", "MiniMax")
    return m09.write_report(tasks, hist, student, teacher_cfg, attempts,
                            run_id, log_path, out_dir)


def main():
    ap = argparse.ArgumentParser(description="全量跑批（订阅积分通路）")
    ap.add_argument("--teacher", required=True, help="base_url|api_key|model")
    ap.add_argument("--tasks", default="all", help="题号(逗号分隔) 或 all")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit", type=int, default=0, help=">0 则只跑前 N 题(调试用)")
    args = ap.parse_args()

    _ensure_proxy_env()

    teacher = tuple(args.teacher.split("|"))
    if len(teacher) != 3:
        print("老师格式: base_url|api_key|model")
        sys.exit(2)

    task_ids = [] if args.tasks == "all" else \
        [x.strip() for x in args.tasks.split(",") if x.strip()]
    tasks = m08.extract_tasks(m08.ROOT_DATA, task_ids)
    if args.limit > 0:
        tasks = tasks[:args.limit]

    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    tasks, log_path, out_dir = run(teacher, tasks, args.attempts, run_id)
    report, total = build_report(tasks, log_path, out_dir, teacher,
                                 args.attempts, run_id)
    print(f"\n总 pass@1 = {total:.3f}  报告: {report}")


if __name__ == "__main__":
    main()
