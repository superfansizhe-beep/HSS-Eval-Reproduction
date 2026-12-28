"""接入 HSS 数据集（./数据集）到阅卷系统管线。

映射关系：
  HSS task['prompt']            -> 阅卷 question
  HSS task['golden_response']   -> 阅卷 reference_answer
  HSS task['rubric_criteria']   -> 阅卷 rubric [{id, content}]
  HSS task['candidate_answer'] -> 阅卷 candidate_answer（模型/学生作答，可为 None）

judge 输入形状（与 01_attempt_ok 契约一致）：
  {"question": ..., "reference_answer": ..., "rubric": [{"id":...}], "candidate_answer": ...}
  判定：judge 产出 criteria met 映射 -> attempt_ok -> pass_at_1 -> dataset_pass_at_1
"""
import json
import importlib.util
from pathlib import Path

ROOT_DELIVERY = Path(__file__).resolve().parent
ROOT_DATA = Path(__file__).resolve().parent / "数据集"

spec = importlib.util.spec_from_file_location("m01", ROOT_DELIVERY / "01_货单-第5步pass_at_1.py")
m01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m01)


def load_tasks() -> list:
    tasks = []
    for line in (ROOT_DATA / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        tasks.append(json.loads(line))
    return tasks


def judge_input(task: dict, candidate_answer=None) -> dict:
    return {
        "task_id": task.get("task_id"),
        "question": task.get("prompt"),
        "reference_answer": task.get("golden_response"),
        "rubric": [
            {"id": c.get("id"), "content": c.get("title")}
            for c in task.get("rubric_criteria") or []
        ],
        "candidate_answer": candidate_answer,
    }


def evaluate(judge_fn, tasks: list) -> dict:
    per_sample = []
    detail = []
    for t in tasks:
        ji = judge_input(t)
        met_flags = judge_fn(ji)
        judge = {
            "error": None,
            "criteria": [
                {"id": c["id"], "met": bool(met_flags.get(c["id"], False))}
                for c in ji["rubric"]
            ],
        }
        ok = m01.attempt_ok(judge, ji["rubric"])
        per_sample.append([ok])
        detail.append((t["task_id"], ok))
    return {
        "task_count": len(tasks),
        "per_sample": per_sample,
        "detail": detail,
        "dataset_pass_at_1": m01.dataset_pass_at_1(per_sample),
    }


if __name__ == "__main__":
    tasks = load_tasks()
    n_rubric = sum(1 for t in tasks if t.get("rubric_criteria"))

    # 冒烟验证管线（stub judge：rubric 全满足 -> 仅验数据接入与统计链路）
    stub = lambda ji: {c["id"]: True for c in ji["rubric"]}
    out = evaluate(stub, tasks)
    print(f"HSS 任务总数 = {out['task_count']}")
    print(f"带 rubric 的任务数 = {n_rubric}")
    print(f"stub 冒烟 dataset pass@1 = {out['dataset_pass_at_1']:.3f}")

    ok_count = sum(1 for _, ok in out["detail"] if ok)
    print(f"stub 下 ok 任务数 = {ok_count} / {out['task_count']}")
