"""Web UI：把 CLI 的三个输入项变成网页表单，后端复用 09 的现成管线。

用法:
  python3 10_web_ui.py [--port 8765] [--open]

设计约束（沿用本项目"零安装"原则）：
  - 只用 Python 标准库 http.server，不引入 Flask 等依赖
  - 业务逻辑全部委托给 09_自动阅卷.py 的 run / write_report，不重复实现
  - API key 从页面表单提交，不落在命令行（避免 ps / shell history 泄露）
"""
import argparse
import json
import threading
import traceback
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import importlib.util

ROOT = Path(__file__).parent


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, ROOT / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m01 = _load("m01", "01_货单-第5步pass_at_1.py")
m08 = _load("m08", "08_两步_提取与提示词.py")
m09 = _load("m09", "09_自动阅卷.py")

HTML = (ROOT / "10_ui.html").read_text(encoding="utf-8")

# 运行态：run_id -> {"log": [...], "running": bool, "error": str|None}
STATE = {}
STATE_LOCK = threading.Lock()


def _task_catalog():
    """题目清单：供页面下拉与题号提示使用。"""
    rows = m08._load_rows(m08.ROOT_DATA)
    return [{"task_id": r.get("task_id", ""),
             "domain": r.get("domain", ""),
             "subdomain": r.get("subdomain", ""),
             "media_type": r.get("media_type", ""),
             "prompt": (r.get("prompt") or "")[:120],
             "n_rubric": len(r.get("rubric_criteria") or [])}
            for r in rows]


def _run_in_thread(cfg, task_ids, attempts, run_id):
    """后台执行跑批，逐题把日志推入 STATE。"""
    def worker():
        with STATE_LOCK:
            STATE[run_id] = {"log": [], "running": True, "error": None, "total": None}
        try:
            student, teacher = cfg
            tasks, hist, log_path, out_dir = m09.run(student, teacher, task_ids,
                                                     attempts, run_id)
            report, total = m09.write_report(tasks, hist, student, teacher,
                                              attempts, run_id, log_path, out_dir)
            with STATE_LOCK:
                STATE[run_id]["total"] = total
                STATE[run_id]["report"] = str(report)
                STATE[run_id]["running"] = False
        except Exception as e:
            with STATE_LOCK:
                STATE[run_id]["running"] = False
                STATE[run_id]["error"] = f"{type(e).__name__}: {e}"
                STATE[run_id]["trace"] = traceback.format_exc()

    t = threading.Thread(target=worker, daemon=True)
    t.start()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # 静默访问日志

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send(200, HTML, "text/html; charset=utf-8")
        elif path == "/api/tasks":
            self._send(200, json.dumps({"tasks": _task_catalog()},
                                       ensure_ascii=False))
        elif path == "/api/state":
            run_id = urlparse(self.path).query
            rid = run_id.split("=")[-1] if "=" in run_id else ""
            with STATE_LOCK:
                st = STATE.get(rid)
            if not st:
                self._send(404, json.dumps({"error": "无此运行"}, ensure_ascii=False))
            else:
                self._send(200, json.dumps(st, ensure_ascii=False))
        elif path == "/api/runs":
            runs = sorted((ROOT / "results").glob("*/统计范式报告.md"))
            self._send(200, json.dumps(
                {"runs": [r.parent.name for r in runs]}, ensure_ascii=False))
        else:
            self._send(404, json.dumps({"error": "not found"}, ensure_ascii=False))

    def do_POST(self):
        path = urlparse(self.path).path
        if path != "/api/run":
            self._send(404, json.dumps({"error": "not found"}, ensure_ascii=False))
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except json.JSONDecodeError:
            self._send(400, json.dumps({"error": "请求体不是合法 JSON"},
                                       ensure_ascii=False))
            return

        def one(field):
            v = (payload.get(field) or "").strip()
            if not v:
                raise ValueError(f"{field} 不能为空")
            return v

        try:
            s_base, s_key, s_model = one("student").split("|")
            t_base, t_key, t_model = one("teacher").split("|")
            attempts = int(payload.get("attempts") or 1)
            raw_tasks = (payload.get("tasks") or "").strip()
            if not raw_tasks:
                raise ValueError("题号不能为空")
            task_ids = [] if raw_tasks == "all" else \
                [x.strip() for x in raw_tasks.split(",") if x.strip()]
            # 提前校验题号，给出可读报错而不是在后台线程里失败
            all_ids = [r.get("task_id", "") for r in m08._load_rows(m08.ROOT_DATA)]
            resolved = m08.resolve_task_ids(all_ids, task_ids)
        except Exception as e:
            self._send(400, json.dumps({"error": str(e)}, ensure_ascii=False))
            return

        run_id = (payload.get("run_id") or "").strip() or \
            datetime.now().strftime("%Y%m%d_%H%M%S")
        cfg = ((s_base, s_key, s_model), (t_base, t_key, t_model))
        _run_in_thread(cfg, resolved, attempts, run_id)
        self._send(200, json.dumps({"run_id": run_id, "tasks": len(resolved),
                                    "attempts": attempts}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="pass1 阅卷系统 Web UI")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}/"
    print(f"阅卷系统 UI 已启动：{url}")
    print("按 Ctrl+C 停止")
    if args.open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
