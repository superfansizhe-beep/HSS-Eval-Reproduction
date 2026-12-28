"""两步阅卷系统 · 第一步+第二步（只做两件事）。

第一步 extract_tasks：按序提取数据集题目信息
    - 题目编号 / 领域 / 媒体绝对路径（图片）或抽帧路径列表（视频，ffmpeg 按 evidence 窗口）
    - 题面 prompt / 参考答案 golden_response / 评分标准 rubric[{id,title}]
第二步 build_prompts：分别生成给学生和给老师的提示词
    - 学生：只给题面 + 媒体（不泄露 golden_response / rubric）
    - 老师：题面 + 参考答案 + 评分标准 + 学生作答 → 输出 criteria met JSON

媒体口径标注：视频任务按 evidence 窗口抽 4 帧（fps 均匀），与 HSS 论文"整段视频"口径有差异。
"""
import base64
import json
import subprocess
import tempfile
from pathlib import Path

ROOT_DATA = Path(__file__).resolve().parent / "数据集"
MAX_IMG_PX = 1568          # 视觉模型通用上限
MAX_IMG_B64 = 4 * 1024 * 1024   # base64 后约 4MB
FRAME_COUNT = 4


# ---------- 第一步：提取 ----------

def _ts_to_sec(ts):
    if not ts:
        return None
    m, s = ts.split(":")
    return int(m) * 60 + float(s)


def _extract_video_frames(video_path: Path, task_id: str, evidence=None) -> list:
    """按 evidence 窗口抽 4 帧到缓存目录，返回帧路径列表；无窗口则全片均分。

    媒体文件损坏（下载残缺等）时抛出 ValueError，由调用方记为该题失败，
    避免把 0 帧或垃圾帧当作正常作答送进模型。
    """
    cache = ROOT_DATA / ".cache" / "frames" / task_id
    cache.mkdir(parents=True, exist_ok=True)
    existing = sorted(cache.glob("frame_*.jpg"))
    if len(existing) >= FRAME_COUNT:
        return existing[:FRAME_COUNT]
    if not video_path.exists():
        raise ValueError(f"媒体文件缺失: {video_path}")
    if video_path.stat().st_size < 10240:
        raise ValueError(f"媒体文件损坏(过小 {video_path.stat().st_size}B): {video_path}")
    dur = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(video_path)], capture_output=True, text=True).stdout.strip() or 0)
    if dur <= 0:
        raise ValueError(f"媒体文件无法解析时长(可能损坏): {video_path}")
    start = _ts_to_sec(evidence[0]) if evidence and evidence[0] else 0.0
    end = _ts_to_sec(evidence[1]) if evidence and evidence[1] else dur
    span = max(end - start, 1.0)
    # 短窗口内 fps 抽帧可能取不到帧，退化为按时间点逐帧抓取
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-to", str(end),
           "-i", str(video_path),
           "-vf", f"fps={FRAME_COUNT}/{span},scale=768:-2",
           "-q:v", "4", str(cache / "frame_%d.jpg")]
    subprocess.run(cmd, capture_output=True)
    frames = sorted(cache.glob("frame_*.jpg"))[:FRAME_COUNT]
    if len(frames) < FRAME_COUNT:
        for p in cache.glob("frame_*.jpg"):
            p.unlink()
        for i in range(FRAME_COUNT):
            offset = start + span * (i + 0.5) / FRAME_COUNT
            subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", f"{offset:.3f}", "-i", str(video_path),
                 "-frames:v", "1", "-vf", "scale=768:-2", "-q:v", "4",
                 str(cache / f"frame_{i+1}.jpg")], capture_output=True)
        frames = sorted(cache.glob("frame_*.jpg"))[:FRAME_COUNT]
    if not frames:
        raise ValueError(f"抽帧失败(媒体可能损坏): {video_path}")
    return frames


def _shrink_image(img_path: Path) -> str:
    """图片超限则压缩，返回 base64。"""
    from PIL import Image
    img = Image.open(img_path)
    if max(img.size) > MAX_IMG_PX:
        img.thumbnail((MAX_IMG_PX, MAX_IMG_PX))
        buf = Path(tempfile.mkstemp(suffix=".jpg")[1])
        img.convert("RGB").save(buf, quality=85)
        data = buf.read_bytes()
        buf.unlink()
    else:
        data = img_path.read_bytes()
    return base64.b64encode(data).decode()


def _load_rows(root: Path) -> list:
    """读取 test.jsonl 全部行。"""
    rows = []
    for line in (root / "data" / "test.jsonl").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def resolve_task_ids(all_ids: list, wanted: list) -> list:
    """把用户给的题目编号解析为完整 task_id 列表（按输入顺序，去重）。

    完整 task_id 精确匹配；前缀仅在唯一命中时接受；命中多道时报错并列出候选。
    """
    wanted = [w.strip() for w in wanted if w.strip()]
    if not wanted:
        return list(all_ids)
    idset = set(all_ids)
    resolved, seen = [], set()
    for w in wanted:
        if w in idset:
            hit = w
        else:
            matches = [i for i in all_ids if i.startswith(w)]
            if not matches:
                raise ValueError(f"题目编号不存在：{w}")
            if len(matches) > 1:
                cand = "、".join(matches[:5])
                raise ValueError(
                    f"题目编号前缀不唯一：{w} 命中 {len(matches)} 道题"
                    f"（如 {cand}），请补全为完整 task_id")
            hit = matches[0]
        if hit not in seen:
            seen.add(hit)
            resolved.append(hit)
    return resolved


def _probe_duration(video_path: Path) -> float:
    """取视频时长（秒）。取不到返回 None。"""
    try:
        r = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(video_path)],
            capture_output=True, text=True, timeout=60)
        return float(r.stdout.strip() or 0)
    except Exception:
        return None


def extract_tasks(dataset_root: Path, task_ids: list) -> list:
    """按题目编号顺序提取题目；task_ids 为空 = 全部。媒体路径解析为绝对路径。

    编号解析规则见 resolve_task_ids：完整 task_id 精确匹配，前缀需唯一命中。
    单题媒体损坏时不中断整批：该题 media_error 字段记录原因，frames 为空。
    """
    root = Path(dataset_root)
    rows = _load_rows(root)
    by_id = {r.get("task_id", ""): r for r in rows}
    order = resolve_task_ids(list(by_id), task_ids)
    tasks = []
    for tid in order:
        t = by_id[tid]
        media_abs = root / t["media_path"]
        frames = []
        media_error = None
        duration = None
        if t["media_type"] == "video":
            try:
                frames = _extract_video_frames(
                    media_abs, tid, (t.get("evidence_start"), t.get("evidence_end")))
                duration = _probe_duration(media_abs)
            except Exception as e:
                media_error = f"{type(e).__name__}: {str(e)[:180]}"
        tasks.append({
            "task_id": tid,
            "domain": t.get("domain"),
            "subdomain": t.get("subdomain"),
            "media_type": t.get("media_type"),
            "media_path": str(media_abs),
            "frames": [str(f) for f in frames],
            "duration": duration,
            "media_error": media_error,
            "prompt": t.get("prompt"),
            "golden_response": t.get("golden_response"),
            "rubric": [{"id": c["id"], "title": c["title"]}
                       for c in t.get("rubric_criteria") or []],
            "evidence": (t.get("evidence_start"), t.get("evidence_end")),
        })
    return tasks


# ---------- 第二步：生成提示词 ----------

# 判分 prompt：逐条对齐 HSS 论文附录 C.6 的 judge system prompt。
# 原文 6 条规则一条不漏——特别是第 3 条（自相矛盾即不算满足）、
# 第 4 条（多余的正确细节不加分也不扣分）、第 5 条（参考答案为准）。
# 旧版本只有一句「语义上满足即 met=true」，会让老师对
# 「主结论对但证据细节错」和「同义表述」两种情况的判定偏离论文口径。
TEACHER_TEMPLATE = """You are a strict, impartial grader for the Humanity's Sixth Sense (HSS) visual reasoning benchmark. You are given a question about a piece of media, a human-written reference answer that is authoritative and correct, a list of rubric criteria, and a candidate answer from a model under evaluation.
Grade the candidate answer against each rubric criterion independently.

【Question】{prompt}
【Reference answer】{golden_response}
【Rubric criteria】
{rubric_lines}
【Candidate answer】{candidate_answer}

Rules:
1. A criterion is met only if the candidate answer actually asserts what the criterion requires. Do not infer or give credit for near-misses, hedges, or contradictions.
2. Wording may differ from the reference; judge meaning, not phrasing. Synonyms, equivalent directions (e.g. 'right to left' vs 'leftward'), and equivalent units count.
3. If the candidate answer states the required content but also states a contradicting alternative, the criterion is NOT met.
4. Extra correct detail neither helps nor hurts. Extra incorrect detail only matters if it contradicts a criterion.
5. Treat the reference answer as ground truth when the candidate disagrees with it.
6. Judge only the criteria given. Do not invent criteria.

Return ONLY a JSON object, no prose and no markdown fences, in exactly this form:
{{"criteria": [{{"id": "<criterion id>", "met": true|false, "justification": "<one short sentence citing the candidate answer>"}}], "overall_comment": "<one sentence overall assessment>"}}"""

# 媒体前导（论文附录 C.6）：题目之前先声明媒体形态。
# 论文明确要求视频任务提示模型「跨时间推理动作与事件顺序」，
# 缺了这段，模型容易只描述单帧画面。
MEDIA_PREAMBLE_IMAGE = "An image is attached."

MEDIA_PREAMBLE_VIDEO = (
    "A video ({duration}s) is attached. "
    "Reason about motion and event order across time.")

MEDIA_PREAMBLE_FRAMES = (
    "The video below is provided as {n} frames sampled uniformly at "
    "{fps} frames per second (video duration {duration}s), in chronological "
    "order. Treat the frames as one continuous video and reason about "
    "motion and event order across them.")

# 视频任务：明确告知模型收到的是抽帧画面。
# 实测（glm-4.6）：仅给原始题面时，模型会答"我看不到视频内容"或按先验猜测；
# 显式说明"以下 N 帧按时间顺序抽取"后，模型能稳定基于画面作答。
#
# 注意：这里只能做通用的"抽帧"说明，绝不能写死某一题的专属问法
# （曾误写"给出画面中以特写方式出现的人数"，会污染全部视频题的作答）。
VIDEO_PROMPT_TEMPLATE = """{preamble}

【题目】{prompt}

请仅依据这些画面中可见的内容作答。"""


def media_preamble(task: dict) -> str:
    """按媒体形态生成论文口径的媒体前导。"""
    if task["media_type"] == "image":
        return MEDIA_PREAMBLE_IMAGE
    duration = task.get("duration")
    if task.get("native_video"):
        return MEDIA_PREAMBLE_VIDEO.format(
            duration=f"{duration:.1f}" if duration else "unknown")
    return MEDIA_PREAMBLE_FRAMES.format(
        n=len(task.get("frames") or []),
        fps=task.get("fps", 2),
        duration=f"{duration:.1f}" if duration else "unknown")


def build_prompts(task: dict, candidate_answer=None) -> dict:
    """返回 {"student": [...content parts...], "teacher": str}。
    学生内容为 OpenAI 兼容 parts（text + image_url）；老师为纯文本判分指令。"""
    # 学生：媒体前导 + 题面 + 媒体，不带参考答案/评分标准
    if task["media_type"] == "image":
        parts = [{"type": "text",
                  "text": f"{media_preamble(task)}\n\n{task['prompt']}"}]
        parts.append({"type": "image_url",
                      "image_url": {"url": f"data:image/jpeg;base64,{_shrink_image(Path(task['media_path']))}"}})
    else:
        parts = [{"type": "text", "text": VIDEO_PROMPT_TEMPLATE.format(
            preamble=media_preamble(task), prompt=task["prompt"])}]
        mime = "image/jpeg"
        for fp in task["frames"]:
            b64 = base64.b64encode(Path(fp).read_bytes()).decode()
            parts.append({"type": "image_url",
                          "image_url": {"url": f"data:{mime};base64,{b64}"}})
    # 老师：全量判分材料
    rubric_lines = "\n".join(f"- {r['id']}：{r['title']}" for r in task["rubric"])
    teacher = TEACHER_TEMPLATE.format(
        prompt=task["prompt"], golden_response=task["golden_response"],
        rubric_lines=rubric_lines, candidate_answer=candidate_answer or "")
    return {"student": parts, "teacher": teacher}


if __name__ == "__main__":
    import sys
    ids = sys.argv[1:] or []
    tasks = extract_tasks(ROOT_DATA, ids)
    print(f"提取 {len(tasks)} 题")
    for t in tasks:
        print(f"\n=== {t['task_id']} | {t['domain']} / {t['subdomain']} | {t['media_type']} ===")
        print(f"媒体: {t['media_path']}" + (f" (+{len(t['frames'])}帧)" if t["frames"] else ""))
        print(f"题面: {t['prompt'][:80]}...")
        print(f"评分标准 {len(t['rubric'])} 条: {t['rubric'][0]['title'][:50] if t['rubric'] else '-'}...")
        p = build_prompts(t, candidate_answer="（示例学生作答）")
        print(f"学生提示词 parts: {len(p['student'])}（1 text + {len(p['student'])-1} media）")
        print(f"老师提示词: {len(p['teacher'])} 字符")
