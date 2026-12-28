from typing import List, Dict, Any

def attempt_ok(judge: Dict[str, Any], rubric: List[Dict[str, str]]) -> bool:
    if judge.get("error"):
        return False
    met = {c["id"]: bool(c.get("met")) for c in judge.get("criteria", [])}
    return all(met.get(r["id"], False) for r in rubric)

def pass_at_1(attempts: List[bool]) -> float:
    return sum(attempts) / len(attempts) if attempts else 0.0

def dataset_pass_at_1(per_sample: List[List[bool]]) -> float:
    return sum(pass_at_1(a) for a in per_sample) / len(per_sample) if per_sample else 0.0

if __name__ == "__main__":
    # 示例：3 道题，各作答 3 次（A_i=3，论文主表）
    samples = [[True, False, True], [False, False, False], [True, True, True]]
    print(f"数据集总 pass@1 = {dataset_pass_at_1(samples):.3f}")
