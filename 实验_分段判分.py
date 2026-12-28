"""决定性实验：抽帧口径的 pass@1 到底被「4 段拼接」抬高了多少。

做法：
  1. 重新对 20 道视频题跑 describe_images（4 帧），**保留 4 段独立答案**（不拼接）
  2. 把每一段**单独**交给老师判分 → 每题得到 4 个布尔值
  3. 对比三个口径：
       A. 拼接后判（抽帧口径实测）—— 老师看到 4 段混排
       B. 任一段对就算对（best-of-4）
       C. 每段单独判分的真实均值（单次尝试水平）
       D. 整段视频单次作答（整段口径）

用法: python3 实验_分段判分.py
"""
import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).parent
DATA_ROOT = Path(__file__).resolve().parent / "数据集"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m01 = _load("m01", "01_货单-第5步pass_at_1.py")
m08 = _load("m08", "08_两步_提取与提示词.py")
m09 = _load("m09", "09_自动阅卷.py")
m12 = _load("m12", "12_全量跑批.py")

OUT = ROOT / "results" / "seg_judge"
OUT.mkdir(parents=True, exist_ok=True)
LOG = OUT / "segments.jsonl"


def judge_one(teacher_cfg, task, answer):
    """老师对单段答案判分，返回 (ok, met)。"""
    jtext, jerr = m12.call_teacher(
        teacher_cfg, m08.build_prompts(task, answer)["teacher"], temperature=0.0)
    if jerr:
        return False, None
    met = m09.parse_judge(jtext)
    ok = m01.attempt_ok(
        {"error": None if met is not None else "judge_parse_failed",
         "criteria": [{"id": k, "met": v} for k, v in (met or {}).items()]},
        task["rubric"])
    return ok, met


def main():
    teacher_cfg = ("https://api.deepseek.com/v1",
                   __import__("os").environ["DEEPSEEK_KEY"],
                   "deepseek-flash")
    m12._ensure_proxy_env()

    ids = [l.strip() for l in open("/tmp/vidids.txt").read().strip().split("\n")[1].split(",")]
    tasks = m08.extract_tasks(DATA_ROOT, ids)
    print(f"提取 {len(tasks)} 道视频题", flush=True)

    done = set()
    if LOG.exists():
        for l in LOG.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done.add((r["task_id"], r["seg"]))

    for t in tasks:
        files = m12.prepare_media(t)
        items = [{"url": m12.upload_temp_url(f), "prompt": t["prompt"]} for f in files]
        results = m12.describe_images(items)
        segs = [(r.get("description") or "").strip()
                for r in results if r.get("success")]
        segs = [s for s in segs if s]
        print(f"  {t['task_id'][:12]} 拿到 {len(segs)} 段", flush=True)
        for i, s in enumerate(segs):
            if (t["task_id"], i) in done:
                continue
            ok, met = judge_one(teacher_cfg, t, s)
            rec = {"task_id": t["task_id"], "seg": i, "ok": ok, "met": met,
                   "len": len(s), "answer": s}
            with LOG.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"    段{i}: ok={ok} ({len(s)}字符)", flush=True)


if __name__ == "__main__":
    main()
