"""对比 lottery40（抽帧口径）与 lottery40_fullvideo（整段口径）的逐题结果。"""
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
            out[r["task_id"]] = r
    return out


old = load(ROOT / "results/lottery40/judge_results.jsonl")
new = load(ROOT / "results/lottery40_fullvideo/judge_results.jsonl")

vids = [t for t in new if ds[t]["media_type"] == "video"]
print(f"抽帧口径视频题 {len([t for t in old if ds[t]['media_type']=='video'])} 题")
print(f"整段口径视频题 {len(vids)} 题\n")

flip_up, flip_dn, same, err = [], [], [], []
for t in sorted(vids):
    o, n = old.get(t), new[t]
    if n.get("error"):
        err.append(t)
        tag = "整段报错"
    elif not o:
        continue
    elif o["ok"] and not n["ok"]:
        flip_dn.append(t)
        tag = "抽帧对→整段错"
    elif not o["ok"] and n["ok"]:
        flip_up.append(t)
        tag = "抽帧错→整段对"
    else:
        same.append((t, o["ok"]))
        tag = "都错" if not n["ok"] else "都对"
    print(f"{t[:14]}  {ds[t]['domain'][:28]:30s} 抽帧={str(o['ok']) if o else '?':5s} 整段={str(n['ok']):5s}  {tag}")

n = len(vids)
ok_new = sum(1 for t in vids if new[t].get("ok"))
ok_old = sum(1 for t in vids if old.get(t, {}).get("ok"))
print(f"\n视频 pass@1：抽帧 {ok_old}/{n} = {ok_old/n:.3f}   →   整段 {ok_new}/{n} = {ok_new/n:.3f}")
print(f"翻转：变对 {len(flip_up)} 题 / 变错 {len(flip_dn)} 题 / 整段报错 {len(err)} 题")

print("\n--- 整段报错明细 ---")
for t in err:
    print(f"  {t}: {new[t].get('error')}")

print("\n--- 变对明细 ---")
for t in flip_up:
    print(f"  {t[:14]} {ds[t]['prompt'][:110]}")
    for c in ds[t]["rubric_criteria"]:
        print(f"     RUBRIC: {c['title'][:130]}")
    print(f"     整段答案: {(new[t]['answer'] or '')[:400]}")

print("\n--- 变错明细 ---")
for t in flip_dn:
    print(f"  {t[:14]} {ds[t]['prompt'][:110]}")
    for c in ds[t]["rubric_criteria"]:
        print(f"     RUBRIC: {c['title'][:130]}")
    print(f"     抽帧答案: {(old[t]['answer'] or '')[:300]}")
    print(f"     整段答案: {(new[t]['answer'] or '')[:300]}")

# 域别聚合
from collections import defaultdict
for label, data in (("抽帧", old), ("整段", new)):
    agg = defaultdict(lambda: [0, 0])
    for t in data:
        if ds[t]["media_type"] != "video":
            continue
        agg[ds[t]["domain"]][0] += bool(data[t].get("ok"))
        agg[ds[t]["domain"]][1] += 1
    print(f"\n--- {label}口径 分域 ---")
    for k, (c, tot) in sorted(agg.items(), key=lambda x: -x[1][0] / max(x[1][1], 1)):
        print(f"  {k:38s} {c}/{tot} = {c/max(tot,1):.3f}")
