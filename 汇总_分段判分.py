"""汇总分段判分实验：量化抽帧口径的 best-of-4 膨胀。

四个口径：
  A. 拼接后判（抽帧口径实测，lottery40 的 video pass@1 = 0.300）
  B. 任一段对就算对（best-of-4，每段单独判分后取 max）
  C. 每段单独判分的真实均值（单次尝试水平）
  D. 整段视频单次作答（整段口径）
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DS = Path(__file__).resolve().parent / "数据集/data/test.jsonl"

ds = {}
for l in open(DS):
    if l.strip():
        d = json.loads(l)
        ds[d["task_id"]] = d


def load(p):
    out = {}
    for l in open(p):
        if l.strip():
            r = json.loads(l)
            out.setdefault(r["task_id"], []).append(r)
    return out


segs = load(ROOT / "results/seg_judge/segments.jsonl")
old = load(ROOT / "results/lottery40/judge_results.jsonl")
new = load(ROOT / "results/lottery40_fullvideo/judge_results.jsonl")
retry = load(ROOT / "results/lottery40_fullvideo_retry/judge_results.jsonl")

# 整段口径取两轮里更好的那一次
whole = {}
for t in list(new) + list(retry):
    for r in new.get(t, []) + retry.get(t, []):
        if r.get("error"):
            whole.setdefault(t, r)
        else:
            whole[t] = r
            break
    else:
        if t in whole:
            continue

ids = [t for t in segs if t in old]
print(f"分段实验覆盖 {len(ids)} 道视频题\n")

print(f"{'task_id':16s} {'域':30s} {'A拼接':6s} {'B任一段':8s} "
      f"{'C单段均值':10s} {'D整段':6s}")
A = B = C = D = 0
n = 0
for t in sorted(ids):
    ss = segs[t]
    oks = [s["ok"] for s in ss]
    a = old[t][0]["ok"]
    b = any(oks)
    c = sum(oks) / len(oks)
    d = whole.get(t, {}).get("ok", False)
    n += 1
    A += a
    B += b
    C += c
    D += d
    print(f"{t[:15]:16s} {ds[t]['domain'][:28]:30s} "
          f"{str(a):6s} {str(b):8s} {c:<10.2f} {str(d):6s}   "
          f"段{''.join('T' if o else 'F' for o in oks)}")

print(f"\n共 {n} 道视频题")
print(f"  A 拼接后判（抽帧口径实测）      {A}/{n} = {A/n:.3f}")
print(f"  B 任一段对（best-of-4）         {B}/{n} = {B/n:.3f}")
print(f"  C 单段真实均值（单次尝试水平）  {C/n:.3f}")
print(f"  D 整段视频单次作答              {D}/{n} = {D/n:.3f}")
print(f"\n  拼接相对单段均值的膨胀：{(A/n)/(C/n) if C else 0:.2f}×")
print(f"  best-of-4 相对单次尝试的膨胀：  {(B/n)/(C/n) if C else 0:.2f}×")

errs = [t for t in whole if whole[t].get("error")]
print(f"\n整段口径报错 {len(errs)} 题: {', '.join(t[:14] for t in errs)}")
