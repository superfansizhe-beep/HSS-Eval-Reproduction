"""对比 lottery40 两条口径（整段视频 / 抽帧拼接）在 A_i=3 下的结果。

论文附录 C.4 式 3：
    pass@1 = (1/n) * Σ_i (1/A_i) * Σ_a c_i^a
即每次作答算一条 attempt，全部正确才算这题对；题与题之间等权。
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DS = Path(__file__).resolve().parent / "数据集/data/test.jsonl"

ds = {}
with open(DS) as fh:
    for l in fh:
        if l.strip():
            d = json.loads(l)
            ds[d["task_id"]] = d


def load(p):
    out = defaultdict(list)
    with open(p) as fh:
        for l in fh:
            if l.strip():
                r = json.loads(l)
                out[r["task_id"]].append(r)
    return out


def pass_at_1(attempts):
    """论文口径：全部 attempt 正确才算这题对；题内等权、题间等权。"""
    return sum(1 for a in attempts if a["ok"]) / len(attempts) if attempts else 0.0


def report(name, path):
    recs = load(path)
    n = len(recs)
    total = sum(pass_at_1(v) for v in recs.values()) / n if n else 0.0
    mt = defaultdict(list)
    dom = defaultdict(list)
    dommt = defaultdict(list)
    sub = defaultdict(list)
    errs = sum(1 for v in recs.values() for r in v if r.get("error"))
    n_att = sum(len(v) for v in recs.values())
    for t, v in recs.items():
        d = ds[t]
        mt[d["media_type"]].append(pass_at_1(v))
        dom[d["domain"]].append(pass_at_1(v))
        dommt[(d["domain"], d["media_type"])].append(pass_at_1(v))
        sub[d["subdomain"]].append(pass_at_1(v))
    return {
        "name": name, "n": n, "n_att": n_att, "errs": errs, "total": total,
        "mt": {k: (sum(v) / len(v), len(v)) for k, v in mt.items()},
        "dom": {k: (sum(v) / len(v), len(v)) for k, v in dom.items()},
        "dommt": {k: (sum(v) / len(v), len(v)) for k, v in dommt.items()},
        "sub": {k: (sum(v) / len(v), len(v)) for k, v in sub.items()},
        "recs": recs,
    }


RUNS = [
    ("整段视频(论文口径)", ROOT / "results/lot40_whole_a3/judge_results.jsonl"),
    ("抽4帧拼接(旧口径)", ROOT / "results/lot40_frames_a3/judge_results.jsonl"),
]

res = []
for name, p in RUNS:
    if not p.exists():
        print(f"[跳过] {name}: {p} 还没有结果")
        continue
    res.append(report(name, p))

if not res:
    sys.exit(1)

for r in res:
    print(f"\n{'='*78}\n【{r['name']}】  {r['n']} 题 / {r['n_att']} 次作答 / 报错 {r['errs']}")
    print(f"  总 pass@1 = {r['total']:.3f}")
    for k, (v, c) in sorted(r["mt"].items()):
        print(f"    {k:6s} {v:.3f}  ({c} 题)")
    print("  分域:")
    for k, (v, c) in sorted(r["dom"].items(), key=lambda x: -x[1][0]):
        print(f"    {k:38s} {v:.3f}  ({c} 题)")
    print("  域 × 媒体:")
    for (d0, m), (v, c) in sorted(r["dommt"].items()):
        print(f"    {d0:38s} {m:6s} {v:.3f}")

if len(res) == 2:
    a, b = res
    ga = a["mt"].get("image", (0,))[0], a["mt"].get("video", (0,))[0]
    gb = b["mt"].get("image", (0,))[0], b["mt"].get("video", (0,))[0]
    print(f"\n{'='*78}\n【两边对照】")
    print(f"  {'':22s} {'image':>8s} {'video':>8s} {'差距':>8s} {'总':>8s}")
    for r in res:
        i, v = r["mt"].get("image", (0,))[0], r["mt"].get("video", (0,))[0]
        print(f"  {r['name']:22s} {i:8.3f} {v:8.3f} {i-v:+8.3f} {r['total']:8.3f}")
    # 逐题翻转
    common = set(a["recs"]) & set(b["recs"])
    flip_up, flip_dn = [], []
    for t in common:
        pa, pb = pass_at_1(a["recs"][t]), pass_at_1(b["recs"][t])
        if pb > pa:
            flip_up.append(t)
        elif pa > pb:
            flip_dn.append(t)
    print(f"\n  逐题对比（{len(common)} 题共同）")
    print(f"    整段更好: {len(flip_up)} 题   抽帧更好: {len(flip_dn)} 题   持平: "
          f"{len(common)-len(flip_up)-len(flip_dn)} 题")
