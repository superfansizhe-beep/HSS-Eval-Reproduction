"""自动阅卷 CLI：学生API + 老师API + 题目编号 → 测试 → 打分 → 统计范式文件。

用法:
  python3 09_自动阅卷.py --student <base_url>|<api_key>|<model> \\
                         --teacher <base_url>|<api_key>|<model> \\
                         --tasks 6a9e06bc,6a878e23 [--attempts 1] [--run-id myrun]

流程: extract_tasks(08) → 学生作答(视觉) → 老师判分(temperature=0, JSON) →
      attempt_ok(01) → pass_at_1 → dataset_pass_at_1 → 统计范式 markdown + jsonl 证据。
断点续跑: 同 --run-id 的已完成 (task,attempt) 自动跳过（结果逐条落盘 results/<run_id>/）。
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent))
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "m08", Path(__file__).parent / "08_两步_提取与提示词.py")
m08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m08)
_spec1 = importlib.util.spec_from_file_location(
    "m01", Path(__file__).parent / "01_货单-第5步pass_at_1.py")
m01 = importlib.util.module_from_spec(_spec1)
_spec1.loader.exec_module(m01)

RETRY = 3
TIMEOUT = 120


def _is_anthropic(base: str) -> bool:
    """Anthropic 兼容端点（/api/anthropic 或 api.anthropic.com）。"""
    b = base.rstrip("/")
    return "/anthropic" in b or "api.anthropic.com" in b


def _parts_to_anthropic(parts) -> list:
    """OpenAI parts → Anthropic content blocks。

    text → {"type":"text"}；image_url(data:...) → {"type":"image","source":{...base64}}
    """
    blocks = []
    for p in parts:
        if p.get("type") == "text":
            blocks.append({"type": "text", "text": p["text"]})
        elif p.get("type") == "image_url":
            url = p["image_url"]["url"]
            m = re.match(r"data:(image/[a-z]+);base64,(.+)", url, re.S)
            if m:
                blocks.append({"type": "image",
                               "source": {"type": "base64",
                                          "media_type": m.group(1),
                                          "data": m.group(2)}})
    return blocks


def _anthropic_reply(resp_json: dict) -> str:
    """提取 Anthropic 响应正文。

    glm 系列默认开启 thinking，thinking 块会先占满 max_tokens；
    调用方已显式关闭 thinking，此处仍按 text 块优先提取。
    """
    blocks = resp_json.get("content") or []
    texts = [b.get("text", "") for b in blocks if b.get("type") == "text"]
    return "".join(texts)


def call_api(cfg, content, temperature=0.0, max_tokens=2048):
    """调用 chat/completions，自动适配 OpenAI 兼容与 Anthropic 兼容端点。

    返回 (text, error)。OpenAI: content 为 str 或 parts 列表；
    Anthropic: content 为 str 或 parts 列表（自动转 content blocks）。
    """
    base, key, model = cfg
    last = ""
    for i in range(RETRY):
        try:
            if _is_anthropic(base):
                if isinstance(content, str):
                    msg_content = content
                else:
                    msg_content = _parts_to_anthropic(content)
                body = {"model": model, "max_tokens": max_tokens,
                        "temperature": temperature,
                        "thinking": {"type": "disabled"},
                        "messages": [{"role": "user", "content": msg_content}]}
                r = httpx.post(f"{base.rstrip('/')}/v1/messages", json=body,
                               headers={"x-api-key": key,
                                        "anthropic-version": "2023-06-01"},
                               timeout=TIMEOUT)
                if r.status_code == 200:
                    text = _anthropic_reply(r.json())
                    if text.strip():
                        return text, None
                    last = "empty_response: 模型返回空正文"
                    continue
            else:
                if isinstance(content, str):
                    msg_content = content
                else:
                    msg_content = content
                body = {"model": model, "temperature": temperature,
                        "max_tokens": max_tokens,
                        "thinking": {"type": "disabled"},
                        "messages": [{"role": "user", "content": msg_content}]}
                r = httpx.post(f"{base.rstrip('/')}/chat/completions", json=body,
                               headers={"Authorization": f"Bearer {key}"},
                               timeout=TIMEOUT)
                if r.status_code == 200:
                    text = r.json()["choices"][0]["message"]["content"]
                    if text and text.strip():
                        return text, None
                    last = "empty_response: 模型返回空正文"
                    continue
            last = f"HTTP {r.status_code}: {r.text[:120]}"
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:120]}"
        time.sleep(2 ** i)
    return None, last


def parse_judge_detail(text):
    """剥离 markdown 标记后解析判分 JSON，返回 {id: {met, justification}}；失败返回 None。

    旧版只保留 bool(met)，把老师自己写的 justification 整条丢掉：
    证据包里 120 次判分因此没有任何可审计的理由，既查不出宽松/误判，
    也无法复核每条 rubric 到底为什么被算作满足。
    """
    if not text:
        return None
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return None
    try:
        j = json.loads(m.group(0))
        out = {}
        for c in j.get("criteria", []):
            out[c["id"]] = {"met": bool(c.get("met")),
                            "justification": (c.get("justification") or "").strip()}
        return out
    except (json.JSONDecodeError, AttributeError, KeyError, TypeError):
        return None


def parse_judge(text):
    """解析判分 JSON，返回 {id: bool}；失败返回 None。"""
    detail = parse_judge_detail(text)
    if detail is None:
        return None
    return {k: v["met"] for k, v in detail.items()}


def run(student, teacher, task_ids, attempts, run_id):
    out_dir = Path(__file__).parent / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "judge_results.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["task_id"], r["attempt"]))

    tasks = m08.extract_tasks(m08.ROOT_DATA, task_ids)
    print(f"提取 {len(tasks)} 题，每题 {attempts} 次作答；已完成 {len(done)} 条将跳过")
    per_sample = {t["task_id"]: [] for t in tasks}
    records = []
    for t in tasks:
        stu_parts = m08.build_prompts(t)["student"]
        for a in range(1, attempts + 1):
            if (t["task_id"], a) in done:
                continue
            answer, err = call_api(student, stu_parts, temperature=0.7)
            if err or not (answer or "").strip():
                # 空作答视为失败：重试耗尽或模型返回空正文时都要显式记录，
                # 避免空答案被当成"答错"混入 pass@1 统计。
                reason = err or "empty_answer"
                print(f"  [学生失败] {t['task_id']}#{a}: {reason}")
                record = {"task_id": t["task_id"], "attempt": a, "answer": None,
                          "error": f"student:{reason}", "met": None, "ok": False}
            else:
                judge_text, jerr = call_api(
                    teacher, m08.build_prompts(t, answer)["teacher"], temperature=0.0)
                met = parse_judge(judge_text) if not jerr else None
                detail = parse_judge_detail(judge_text) if not jerr else None
                ok = m01.attempt_ok(
                    {"error": jerr or ("judge_parse_failed" if met is None else None),
                     "criteria": [{"id": k, "met": v["met"],
                                   "justification": v["justification"]}
                                  for k, v in (detail or {}).items()]},
                    t["rubric"])
                record = {"task_id": t["task_id"], "attempt": a, "answer": answer,
                          "error": jerr, "met": met,
                          "justification": {k: v["justification"]
                                            for k, v in (detail or {}).items()},
                          "ok": ok}
                print(f"  [{t['task_id']}#{a}] ok={ok} criteria={sum((met or {}).values())}/{len(t['rubric'])}")
            with log_path.open("a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)
            per_sample[t["task_id"]].append(record["ok"])
    # 汇总（含断点前历史）
    hist = {}
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                hist.setdefault(r["task_id"], []).append(r["ok"])
    return tasks, hist, log_path, out_dir


def compute_total(per_task: list) -> float:
    """数据集总 pass@1 = 各题 pass@1 的平均。

    per_task 元素已是每题的 pass@1 标量（0.0~1.0），
    因此按标量求均值，与 dataset_pass_at_1 的"每题内先求均值再跨题平均"等价。
    """
    valid = [p for p in per_task if p is not None]
    return sum(valid) / len(valid) if valid else 0.0


def media_protocol_note(tasks):
    """按本次跑批**真实**的媒体协议生成口径标注（不再写死）。

    旧版把「抽 4 帧」写死在报告尾部，结果整段视频跑批的证据包
    （results/lot40_whole_a3/统计范式报告.md）也印着
    「与 HSS 论文整段视频口径有差异」——而那次跑的就是原生整段视频通路，
    评审一翻证据就会质疑主结果的口径是否真的对齐了论文。
    """
    vids = [t for t in tasks if t.get("media_type") == "video"]
    if not vids:
        return "> 口径标注: 全部为图片任务，直接送原图；老师判分 temperature=0。"
    if any(t.get("native_video") for t in vids):
        return ("> 口径标注: 视频任务以**整段视频**送学生，"
                "与 HSS 论文附录 C.2 口径一致；老师判分 temperature=0。")
    n = len(vids[0].get("frames") or [])
    fps = vids[0].get("fps", 2)
    return (f"> 口径标注: 视频任务按 evidence 窗口抽 **{n} 帧**（{fps} fps）送学生，"
            "与 HSS 论文整段视频口径有差异；老师判分 temperature=0。")


def write_report(tasks, hist, student, teacher, attempts, run_id, log_path, out_dir):
    rows, per_task = [], []
    for t in tasks:
        oks = hist.get(t["task_id"], [])
        p1 = m01.pass_at_1(oks) if oks else None
        per_task.append(p1)
        rows.append((t["task_id"], t["domain"], t["media_type"],
                     sum(1 for o in oks if o), len(oks), p1))
    total = compute_total(per_task)
    # 证据文件路径：优先展示相对项目根的路径，位于项目外时展示绝对路径
    try:
        log_ref = log_path.relative_to(Path(__file__).parent)
    except ValueError:
        log_ref = log_path
    # 分域汇总
    domains = {}
    for (tid, dom, mt, ok_n, n, p1), pt in zip(rows, per_task):
        if pt is not None:
            domains.setdefault(dom, []).append(pt)
    md = [f"# 阅卷统计范式报告 · {run_id}", "",
          f"- 运行时间: {datetime.now().isoformat(timespec='seconds')}",
          f"- 学生模型: {student[2]} @ {student[0]}",
          f"- 老师模型: {teacher[2]} @ {teacher[0]}",
          f"- 每题作答次数 A_i: {attempts}；题目数: {len(tasks)}",
          f"- 证据文件: `{log_ref}`", "",
          f"## 数据集总 pass@1 = **{total:.3f}**", "",
          "## 分域统计", "", "| domain | 题数 | pass@1 |", "|---|---|---|"]
    for dom, ps in sorted(domains.items()):
        md.append(f"| {dom} | {len(ps)} | {sum(ps)/len(ps):.3f} |")
    md += ["", "## 逐题明细", "", "| task_id | domain | media | 对/总 | pass@1 |",
           "|---|---|---|---|---|"]
    for tid, dom, mt, ok_n, n, p1 in rows:
        md.append(f"| {tid[:12]} | {dom} | {mt} | {ok_n}/{n} | "
                  f"{'-' if p1 is None else f'{p1:.3f}'} |")
    md += ["", media_protocol_note(tasks),
           "> 失败/解析错误的尝试按未通过计（attempt_ok 契约）。"]
    report = out_dir / "统计范式报告.md"
    report.write_text("\n".join(md) + "\n", encoding="utf-8")
    return report, total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="自动阅卷：学生API+老师API+题目编号")
    ap.add_argument("--student", required=True, help="base_url|api_key|model")
    ap.add_argument("--teacher", required=True, help="base_url|api_key|model")
    ap.add_argument("--tasks", required=True,
                    help="逗号分隔题号(完整 task_id 或唯一前缀) 或 all")
    ap.add_argument("--attempts", type=int, default=1, help="每题作答次数(论文主表=3)")
    ap.add_argument("--run-id", default=None, help="断点续跑标识")
    args = ap.parse_args()
    student = tuple(args.student.split("|"))
    teacher = tuple(args.teacher.split("|"))
    assert len(student) == 3 and len(teacher) == 3, "API 格式: base_url|api_key|model"
    task_ids = [] if args.tasks == "all" else args.tasks.split(",")
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        tasks, hist, log_path, out_dir = run(student, teacher, task_ids, args.attempts, run_id)
    except ValueError as e:
        print(f"题号解析失败：{e}")
        sys.exit(2)
    report, total = write_report(tasks, hist, student, teacher, args.attempts,
                                 run_id, log_path, out_dir)
    print(f"\n总 pass@1 = {total:.3f}  报告: {report}")
