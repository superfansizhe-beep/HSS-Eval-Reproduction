"""总体测试：01 单元测试（含边界用例）+ 评测管线回归测试。"""
import re, subprocess, sys, importlib.util
from pathlib import Path

ROOT = Path(__file__).parent
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))


def load01():
    spec = importlib.util.spec_from_file_location("m01", ROOT / "01_货单-第5步pass_at_1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = load01()

# ---- 01 单元测试 ----
import math
check("T1 正常数据集输出 0.556",
      math.isclose(m.dataset_pass_at_1([[True, False, True], [False, False, False],
                                        [True, True, True]]), 5 / 9, rel_tol=1e-9))
check("T2 空数据集 → 0.0", m.dataset_pass_at_1([]) == 0.0)
check("T3 空 attempts → 0.0", m.pass_at_1([]) == 0.0)
check("T4 全对 → 1.0", m.pass_at_1([True, True]) == 1.0)
check("T5 全错 → 0.0", m.pass_at_1([False, False]) == 0.0)
check("T6 judge 全 met → True",
      m.attempt_ok({"criteria": [{"id": "a", "met": True}]}, [{"id": "a"}]) is True)
check("T7 judge 部分 met → False",
      m.attempt_ok({"criteria": [{"id": "a", "met": True}, {"id": "b", "met": False}]},
                   [{"id": "a"}, {"id": "b"}]) is False)
check("T8 judge error → False", m.attempt_ok({"error": "parse"}, [{"id": "a"}]) is False)
check("T9 rubric 项缺失 → False",
      m.attempt_ok({"criteria": [{"id": "a", "met": True}]}, [{"id": "a"}, {"id": "z"}]) is False)
check("T10 criteria 缺字段 met → False",
      m.attempt_ok({"criteria": [{"id": "a"}]}, [{"id": "a"}]) is False)

# ---- 验收判据复跑 ----
out = subprocess.run([sys.executable, str(ROOT / "01_货单-第5步pass_at_1.py")],
                     capture_output=True, text=True).stdout.strip()
check("T11 运行输出=数据集总 pass@1 = 0.556", out == "数据集总 pass@1 = 0.556", out)
lines = len((ROOT / "01_货单-第5步pass_at_1.py").read_text().splitlines())
check("T12 01 行数 ≤50", lines <= 50, f"{lines} 行")

# ---- 08 题号解析 + 09 报告统计（回归防护）----
def load_module(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m08 = load_module("m08", "08_两步_提取与提示词.py")
m09 = load_module("m09", "09_自动阅卷.py")

# T22 题号解析：完整 task_id 精确匹配
ids = ["6a9e06bce6e80e99fcf1f818", "6a9e06bce6e80e99fcf1f999",
       "6a878e23bb6c50948ae31a77", "6a8fb651edea000000000001"]
check("T22 完整 task_id 精确匹配",
      m08.resolve_task_ids(ids, ["6a878e23bb6c50948ae31a77"]) == ["6a878e23bb6c50948ae31a77"])

# T23 题号解析：唯一前缀命中
check("T23 唯一前缀命中",
      m08.resolve_task_ids(ids, ["6a8fb651edea000000000001"]) == ["6a8fb651edea000000000001"])

# T24 题号解析：歧义前缀报错并给出候选
try:
    m08.resolve_task_ids(ids, ["6a9e06bc"])
    amb = False
    detail = "未报错"
except ValueError as e:
    amb = "不唯一" in str(e) and "6a9e06bce6e80e99fcf1f818" in str(e)
    detail = str(e)
check("T24 歧义前缀报错并列出候选", amb, detail)

# T24b 题号解析：同前缀的两道真题必须判为歧义
amb2 = False
detail2 = ""
try:
    m08.resolve_task_ids(["6a9e06bce6e80e99fcf1f818", "6a9e06bce6e80e99fcf1f999"], ["6a9e06bc"])
except ValueError as e:
    amb2 = "不唯一" in str(e)
    detail2 = str(e)
check("T24b 同前缀双题判为歧义", amb2, detail2)

# T25 题号解析：不存在的编号报错
try:
    m08.resolve_task_ids(ids, ["zzzzzzzz"])
    miss = False
    detail = "未报错"
except ValueError as e:
    miss = "不存在" in str(e)
    detail = str(e)
check("T25 不存在的编号报错", miss, detail)

# T26 题号解析：按输入顺序 + 去重
check("T26 题号按输入顺序且去重",
      m08.resolve_task_ids(ids, ["6a8fb651edea000000000001", "6a9e06bce6e80e99fcf1f818",
                                 "6a8fb651edea000000000001"])
      == ["6a8fb651edea000000000001", "6a9e06bce6e80e99fcf1f818"])

# T27 compute_total 与 dataset_pass_at_1 语义等价
equiv = True
for per in ([[True, False, True], [False, False, False], [True, True, True]],
            [[True], [False]],
            [[False, False], [False]],
            [[True, True, False], [True, False]]):
    scal = [m.pass_at_1(a) for a in per]
    equiv &= abs(m09.compute_total(scal) - m.dataset_pass_at_1(per)) < 1e-12
check("T27 compute_total 与 dataset_pass_at_1 等价", equiv)

# T28 compute_total 边界：空列表 / 含 None
check("T28 compute_total 空列表→0.0", m09.compute_total([]) == 0.0)
check("T28 compute_total 含None按有效项平均",
      abs(m09.compute_total([None, 1.0, 0.0]) - 0.5) < 1e-12)
check("T28 compute_total 全None→0.0", m09.compute_total([None, None]) == 0.0)

# T29 回归：write_report 遇非零 pass@1 不再崩溃（原 bug：float 传给 dataset_pass_at_1）
import tempfile
try:
    tasks_stub = [{"task_id": "t1", "domain": "D1", "media_type": "image"},
                  {"task_id": "t2", "domain": "D2", "media_type": "image"}]
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        rep_stub, total_stub = m09.write_report(
            tasks_stub, {"t1": [True], "t2": [False]},
            ("u", "k", "sm"), ("u", "k", "tm"), 1,
            "unit", out_dir / "j.jsonl", out_dir)
        ok29 = (abs(total_stub - 0.5) < 1e-12
                and rep_stub.exists()
                and "0.500" in rep_stub.read_text(encoding="utf-8"))
    detail29 = f"total={total_stub} report_exists={rep_stub.exists()}"
except Exception as e:
    ok29, detail29 = False, f"{type(e).__name__}: {e}"
check("T29 write_report 非零 pass@1 不崩溃且出报告", ok29, detail29)

# T30 Anthropic 端点识别
check("T30 anthropic 端点识别",
      m09._is_anthropic("https://open.bigmodel.cn/api/anthropic") and
      m09._is_anthropic("https://api.anthropic.com") and
      not m09._is_anthropic("https://open.bigmodel.cn/api/paas/v4"))

# T31 OpenAI parts → Anthropic content blocks
blocks = m09._parts_to_anthropic([
    {"type": "text", "text": "看图"},
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}])
ok31 = (len(blocks) == 2 and blocks[0] == {"type": "text", "text": "看图"}
        and blocks[1]["type"] == "image"
        and blocks[1]["source"]["media_type"] == "image/jpeg"
        and blocks[1]["source"]["data"] == "QUJD")
check("T31 parts 转 Anthropic blocks", ok31, str(blocks))

# T32 Anthropic 响应正文提取：跳过 thinking 块
reply = m09._anthropic_reply({"content": [
    {"type": "thinking", "thinking": "思考中"},
    {"type": "text", "text": "最终答案"}]})
check("T32 提取正文跳过 thinking 块", reply == "最终答案", repr(reply))
check("T32 仅 thinking 块返回空串",
      m09._anthropic_reply({"content": [{"type": "thinking", "thinking": "x"}]}) == "")

# T33 空作答必须记为失败（而非伪装成"答错"）
src09 = (ROOT / "09_自动阅卷.py").read_text(encoding="utf-8")
check("T33 空作答记为失败并带错误标记",
      "empty_answer" in src09 and "not (answer or \"\").strip()" in src09)
check("T33 空正文触发重试",
      src09.count("empty_response") >= 2)

# T34 视频提示词须声明抽帧画面（否则模型会答"看不到视频内容"）
src08 = (ROOT / "08_两步_提取与提示词.py").read_text(encoding="utf-8")
check("T34 视频提示词含抽帧说明", "VIDEO_PROMPT_TEMPLATE" in src08
      and "按时间顺序抽取" in src08)

# T35 视频任务的 text part 必须走抽帧模板，图片题必须走原始题面
m08b = m08
task_v = {"task_id": "v1", "media_type": "video", "prompt": "P?",
          "frames": [], "rubric": [], "golden_response": "G"}
check("T35 视频任务用抽帧模板",
      "Treat the frames as one continuous video" in m08b.build_prompts(task_v)["student"][0]["text"])
img_sample = next((Path(m08b.ROOT_DATA) / "media" / "images").glob("*.png"), None)
if img_sample:
    task_i = {"task_id": "i1", "media_type": "image", "prompt": "RAWQ",
              "media_path": str(img_sample),
              "frames": [], "rubric": [], "golden_response": "G"}
    try:
        p_i = m08b.build_prompts(task_i)["student"][0]["text"]
        n_parts = len(m08b.build_prompts(task_i)["student"])
    except Exception as e:
        p_i, n_parts = f"EXC:{e}", 0
else:
    p_i, n_parts = "NO_SAMPLE", 0
check("T35 图片任务含原始题面", p_i.endswith("RAWQ"), repr(p_i[:60]))
check("T35 图片任务含媒体前导",
      p_i.startswith("An image is attached."), repr(p_i[:40]))
check("T35 图片任务含1张图", n_parts == 2, f"parts={n_parts}")

# T36 Web UI：页面与后端存在、零第三方依赖
ui_py = (ROOT / "10_web_ui.py").read_text(encoding="utf-8")
ui_html = (ROOT / "10_ui.html").read_text(encoding="utf-8")
check("T36 UI 页面与后端文件就位", bool(ui_py) and bool(ui_html))
check("T36 UI 后端只用标准库",
      "import flask" not in ui_py.lower() and "http.server" in ui_py)
check("T36 UI 复用 09 管线",
      "m09.run" in ui_py and "m09.write_report" in ui_py)
check("T36 UI 页面含三个输入项",
      all(x in ui_html for x in ['id="student"', 'id="teacher"', 'id="tasks"']))
check("T36 UI 页面含挑题辅助",
      "fDomain" in ui_html and "fMedia" in ui_html)

# T37 UI 后端可导入且题号校验生效
try:
    spec = importlib.util.spec_from_file_location("m10", ROOT / "10_web_ui.py")
    m10 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m10)
    ok37 = (len(m10._task_catalog()) == 522
            and m10.m08.resolve_task_ids(["abc123def456789012345678"], ["abc123"]) is not None)
    detail37 = ""
except Exception as e:
    ok37, detail37 = False, f"{type(e).__name__}: {e}"
check("T37 UI 后端可导入且题库完整", ok37, detail37)

# T38 全量跑批模块（connector 通路）
try:
    spec = importlib.util.spec_from_file_location("m12", ROOT / "12_全量跑批.py")
    m12 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m12)
    ok38 = (hasattr(m12, "upload_temp_url") and hasattr(m12, "describe_images")
            and hasattr(m12, "student_answer") and hasattr(m12, "call_teacher"))
    detail38 = ""
except Exception as e:
    ok38, detail38 = False, f"{type(e).__name__}: {e}"
check("T38 全量跑批模块可导入且接口齐备", ok38, detail38)

# T39 全量跑批复用 01/08/09 的既有逻辑，不重复实现统计口径
src12 = (ROOT / "12_全量跑批.py").read_text(encoding="utf-8")
check("T39 全量跑批复用 09.write_report",
      "m09.write_report" in src12 and "m01.attempt_ok" in src12)
check("T39 全量跑批复用 08 题号解析", "m08.extract_tasks" in src12)

# T40 OpenAI 分支须显式关闭 thinking（否则正文被思考过程吃空）
check("T40 OpenAI 分支关闭 thinking",
      src09.count('"thinking": {"type": "disabled"}') >= 2)

# T41 媒体损坏须显式失败，不得把空帧送进模型
src08 = (ROOT / "08_两步_提取与提示词.py").read_text(encoding="utf-8")
check("T41 抽帧对损坏媒体显式报错",
      "抽帧失败" in src08 and "媒体文件损坏" in src08)
check("T41 extract_tasks 单题损坏不中断整批",
      "media_error" in src08 and "except Exception as e:" in src08)
check("T41 短窗口退化按时间点抽帧", "offset = start + span" in src08)

# T42 代理兼容：mcode-tools 只认 HTTP/HTTPS 代理，系统常配 SOCKS5
src12 = (ROOT / "12_全量跑批.py").read_text(encoding="utf-8")
check("T42 注入 HTTP 代理环境变量",
      "_ensure_proxy_env" in src12 and "HTTPS_PROXY" in src12)
check("T42 代理仅注入子进程不污染本进程",
      "_mcode_env" in src12 and "env=_mcode_env()" in src12
      and "os.environ[\"HTTP_PROXY\"]" not in src12)
check("T42 老师端显式直连不走代理", "trust_env=False" in src12)

# T43 视频提示词不得写死某一题的专属问法（曾污染全部视频题）
src08 = (ROOT / "08_两步_提取与提示词.py").read_text(encoding="utf-8")
_ql = src08.split('VIDEO_PROMPT_TEMPLATE = """', 1)
tpl = _ql[1].split('"""', 1)[0] if len(_ql) > 1 else ""
check("T43 视频模板无硬编码专属问法",
      tpl and "特写方式出现的人数" not in tpl and "特写镜头作答" not in tpl, repr(tpl[:60]))
check("T43 视频模板只保留通用抽帧说明",
      "按时间顺序抽取" in src08 and "请仅依据这些画面中可见的内容作答" in src08)

# T44 视频整段直喂管线（connector__matrix__videos_understand）
src13 = (ROOT / "13_视频整段.py").read_text(encoding="utf-8")
check("T44 整段视频管线存在且用 videos_understand",
      "connector__matrix__videos_understand" in src13)
check("T44 整段视频管线处理上传上限",
      "UPLOAD_LIMIT" in src13 and "ffmpeg" in src13 and "prepare_video" in src13)
check("T44 整段视频管线复用 01/08/09",
      "m01.attempt_ok" in src13 and "m08.build_prompts" in src13
      and "m09.write_report" in src13)
check("T44 整段视频管线支持批量",
      "video_info" in src13 and "VIDEO_BATCH" in src13)

# T45 图片题也须批量（逐题 45s × 288 题 = 3.6 小时；8 题一批 75s → 45 分钟）
check("T45 图片批量已实现", "IMAGE_BATCH" in src13
      and "m12.describe_images(items)" in src13)
check("T45 图片批量每图带自己的 prompt",
      '"prompt": q' in src13 and "media_preamble(t)" in src13)

# T46 判分 prompt 须对齐 HSS 论文附录 C.6 的 judge system prompt（6 条规则）
check("T46 判分prompt含论文6条规则",
      all(x in src08 for x in [
          "actually asserts what the criterion requires",
          "judge meaning, not phrasing",
          "contradicting alternative, the criterion is NOT met",
          "Extra correct detail neither helps nor hurts",
          "Treat the reference answer as ground truth",
          "Do not invent criteria"]))
check("T46 判分prompt要求justification字段", '"justification"' in src08)

# T47 媒体前导（论文附录 C.6）
check("T47 三种媒体前导齐备",
      "MEDIA_PREAMBLE_IMAGE" in src08 and "MEDIA_PREAMBLE_VIDEO" in src08
      and "MEDIA_PREAMBLE_FRAMES" in src08)
check("T47 原生视频前导要求跨时间推理",
      "Reason about motion and event order across time" in src08)

# T48 A_i 多次作答必须真正接线（13 曾解析 --attempts 却不传给 run）
check("T48 13的--attempts接进run",
      "attempts=args.attempts" in src13 and "def run(teacher_cfg, tasks, run_id, attempts=1" in src13)
check("T48 13按attempt循环作答",
      "for a in range(1, attempts + 1)" in src13 and '"attempt": a' in src13)

# T49 全量跑批脚本必须用 A_i=3（曾写 --attempts 1，与主表口径和报告预估矛盾，
#     跑出来的是实测不可用的 A_i=1 数字；--report 路径还会让表头 A_i 说谎）
sh_v2 = (ROOT / "跑全量_v2.sh").read_text(encoding="utf-8")
sh_base = (ROOT / "跑全量.sh").read_text(encoding="utf-8")
check("T49 全量脚本不用 A_i=1",
      "--attempts 1" not in sh_v2 and "--attempts 1" not in sh_base)
check("T49 全量脚本用 A_i=3",
      sh_v2.count("--attempts 3") >= 2 and sh_base.count("--attempts 3") >= 2)
check("T49 全量脚本 A_i 与 python 默认一致",
      'ap.add_argument("--attempts", type=int, default=3' in src13
      and 'ap.add_argument("--attempts", type=int, default=3' in src12)
check("T49 全量脚本 run-id 不与旧口径混用",
      'RUN_ID="full_a3"' in sh_base and 'RUN_ID="full_v2"' in sh_v2)

# ---- T78 判分理由必须落盘（否则证据包无法审计判分宽严）----
_JS = ('```json\n{"criteria":[{"id":"a","met":true,'
       '"justification":"the answer states forward"}],'
       '"overall_comment":"ok"}\n```')
_detail = m09.parse_judge_detail(_JS)
check("T78 parse_judge_detail 保留 justification",
      bool(_detail) and _detail.get("a", {}).get("met") is True
      and _detail["a"]["justification"] == "the answer states forward")
check("T78 parse_judge 仍返回 id->bool（向后兼容）",
      m09.parse_judge(_JS) == {"a": True})
check("T78 判分 JSON 解析失败返回 None",
      m09.parse_judge_detail("not json") is None
      and m09.parse_judge("not json") is None)
_src09b = (ROOT / "09_自动阅卷.py").read_text(encoding="utf-8")
_src12b = (ROOT / "12_全量跑批.py").read_text(encoding="utf-8")
_src13b = (ROOT / "13_视频整段.py").read_text(encoding="utf-8")
check("T78 三处落盘都写入 justification",
      all('"justification": {k: v["justification"]' in s
          for s in (_src09b, _src12b, _src13b)))

# ---- T79 报告口径标注必须按真实协议生成（曾写死"抽 4 帧"）----
_note_whole = m09.media_protocol_note(
    [{"media_type": "video", "native_video": True, "duration": 12.0}])
_note_frames = m09.media_protocol_note(
    [{"media_type": "video", "frames": ["a", "b", "c", "d"], "fps": 2}])
check("T79 整段视频跑批标注为整段口径",
      "整段视频" in _note_whole and "抽" not in _note_whole)
check("T79 抽帧跑批标注为抽帧口径",
      "抽 **4 帧**" in _note_frames and "整段视频口径有差异" in _note_frames)
check("T79 报告不再写死抽帧标注",
      '"> 口径标注: 视频任务按 evidence 窗口抽 4 帧送学生，"' not in _src09b
      and "media_protocol_note(tasks)" in _src09b)

# ---- 汇总 ----
failed = [r for r in results if not r[1]]
for name, ok, detail in results:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail and not ok else ""))
print(f"\n{len(results) - len(failed)}/{len(results)} 通过")
sys.exit(1 if failed else 0)
