# -*- coding: utf-8 -*-
"""系统后端：Python 标准库 http.server 提供的 REST API + 静态前端。

零第三方依赖，直接运行:
    python app.py                # 默认 http://127.0.0.1:8000
    python app.py --port 8080
"""
import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from lrrag import config                      # noqa: E402
from lrrag.calibration import FeatureCalibrator   # noqa: E402
from lrrag.corpus import load_jsonl           # noqa: E402
from lrrag.reasoner import Reasoner, MODES    # noqa: E402

WEB = os.path.join(ROOT, "web")
CAL_PATH = os.path.join(ROOT, "experiments", "results", "calibrator.json")

REASONER = None
STATS = None


def boot():
    global REASONER, STATS
    cal = FeatureCalibrator.load(CAL_PATH) if os.path.exists(CAL_PATH) else None
    if cal is None:
        print("[boot] 未找到已训练的校准器，正在用 12 条小样本现场训练 ...")
    REASONER = Reasoner(calibrator=cal)
    if REASONER.calibrator is None or not REASONER.calibrator.trained:
        REASONER.fit_calibrator()
        os.makedirs(os.path.dirname(CAL_PATH), exist_ok=True)
        REASONER.calibrator.save(CAL_PATH)
    docs = load_jsonl(os.path.join(config.DATA_DIR, "docs.jsonl"))
    train = load_jsonl(os.path.join(config.DATA_DIR, "qa_train.jsonl"))
    test = load_jsonl(os.path.join(config.DATA_DIR, "qa_test.jsonl"))
    STATS = {"docs": len(docs), "entities": len(REASONER.entities),
             "triples": len(REASONER.triples), "calibration_samples": len(train),
             "test_questions": len(test), "modes": MODES,
             "threshold": REASONER.calibrator.threshold}
    print("[boot] ready: %d docs / %d triples / %d entities, τ=%.3f" %
          (STATS["docs"], STATS["triples"], STATS["entities"], STATS["threshold"]))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle(self):
        # 浏览器关闭页面时可能主动断开 keep-alive 连接，属正常现象；
        # 不让这种客户端行为在终端刷出堆栈，保持 DEMO 日志整洁。
        try:
            super().handle()
        except (ConnectionResetError, BrokenPipeError):
            pass

    def log_message(self, fmt, *args):
        if "/api/" in (self.path or ""):
            sys.stderr.write("[api] " + (fmt % args) + "\n")

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, ctype):
        try:
            with open(path, "rb") as f:
                self._send(200, f.read(), ctype)
        except OSError:
            self._send(404, {"error": "not found"})

    def do_GET(self):
        u = urlparse(self.path)
        p = u.path
        if p in ("/", "/index.html"):
            self._file(os.path.join(WEB, "index.html"), "text/html; charset=utf-8")
        elif p == "/style.css":
            self._file(os.path.join(WEB, "style.css"), "text/css; charset=utf-8")
        elif p == "/app.js":
            self._file(os.path.join(WEB, "app.js"),
                       "application/javascript; charset=utf-8")
        elif p == "/api/health":
            self._send(200, {"status": "ok", "stats": STATS})
        elif p == "/api/stats":
            self._send(200, STATS)
        else:
            self._send(404, {"error": "not found", "path": p})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/ask":
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n).decode("utf-8"))
            q = (data.get("question") or "").strip()
            mode = data.get("mode", "full")
            if mode not in MODES:
                mode = "full"
            if not q:
                self._send(400, {"error": "question is empty"})
                return
            out = REASONER.answer(q, mode)
            out["system"] = "LowResource-RAG v1.0"
            self._send(200, out)
        except Exception as e:                      # 前端要能看到明确错误，不静默失败
            self._send(500, {"error": "%s: %s" % (type(e).__name__, e)})


def main():
    ap = argparse.ArgumentParser(description="LowResource-RAG 系统后端")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    boot()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print("[boot] serving at http://%s:%d" % (args.host, args.port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[boot] stopped")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
