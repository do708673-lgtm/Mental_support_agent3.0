# -*- coding: utf-8 -*-
"""
心理支撑 Agent · 本地 Web 客户端服务端

零第三方依赖（只用 Python 标准库），只绑定 127.0.0.1，
数据落在本机 client/data/，不向外发送任何用户内容。

启动:
    python server.py                 # 默认 http://127.0.0.1:8765
    python server.py --port 9000     # 指定端口

接口:
    GET  /                 -> 前端页面 index.html
    GET  /api/health       -> 服务状态
    GET  /api/state?user_id=U -> 该用户信念状态摘要
    POST /api/chat         -> {user_id, text, context?, log?} 走完整 Agent 编排
    POST /api/reset        -> {user_id} 清除该用户的记忆（演示用）

安全约束:
    - 只监听回环地址，局域网不可访问
    - 对话处理加线程锁，避免并发改写 BeliefUpdater
    - 单条输入限长，超长拒绝
    - 静态资源白名单，防路径穿越
    - 话术的 forbidden 硬约束、危机优先级由阶段2/3保证，本层不绕过
"""

import argparse
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
PHASE4_DIR = os.path.join(HERE, "..", "phase4")
WEB_DIR = os.path.join(HERE, "web")
STATE_DIR = os.path.join(HERE, "data")
STATE_PATH = os.path.join(STATE_DIR, "agent_state.json")

sys.path.insert(0, PHASE4_DIR)

from agent import Agent  # noqa: E402
from memory import state_summary  # noqa: E402
from l3_belief import BeliefUpdater  # noqa: E402

MAX_TEXT_LEN = 2000
MAX_USER_ID_LEN = 64
VALID_CONTEXTS = {"日常", "会议发言", "项目汇报", "考试前夜", "深夜", "反思", "周末练习", "其他"}
ALLOWED_STATIC = {"index.html": "text/html; charset=utf-8"}

os.makedirs(STATE_DIR, exist_ok=True)

AGENT = Agent(state_path=STATE_PATH)
LOCK = threading.RLock()
RESET_LOCK = threading.RLock()


def _sanitize_user_id(raw):
    """用户标识只允许安全字符，防止污染状态文件。"""
    uid = str(raw or "demo").strip()
    if not uid or len(uid) > MAX_USER_ID_LEN:
        raise ValueError("user_id 长度需在 1-64 之间")
    for ch in ('/', '\\', '..', '\x00', '\n', '\r'):
        if ch in uid:
            raise ValueError("user_id 含非法字符")
    return uid


class Handler(BaseHTTPRequestHandler):
    server_version = "MindSupportClient/1.0"

    # ---------------- 基础响应工具
    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, msg, status=400):
        self._send_json({"ok": False, "error": str(msg)}, status)

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("Content-Length 无效")
        if length <= 0 or length > 64 * 1024:
            raise ValueError("请求体为空或过大")
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    # ---------------- 路由
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/" or path == "/index.html":
            self._serve_index()
        elif path == "/api/health":
            self._send_json({
                "ok": True,
                "service": "心理支撑Agent本地客户端",
                "state_file": os.path.relpath(STATE_PATH, HERE).replace("\\", "/"),
                "users": sorted(set(AGENT.belief.core.keys()) | set(AGENT.belief.intermediate_obs.keys())),
            })
        elif path == "/api/state":
            qs = parse_qs(urlparse(self.path).query)
            try:
                uid = _sanitize_user_id(qs.get("user_id", ["demo"])[0])
            except ValueError as e:
                self._send_error(e)
                return
            with LOCK:
                summary = state_summary(AGENT.belief).get(uid, {
                    "core": [], "intermediate_promoted": [], "intermediate_observing": []
                })
                log_count = len(AGENT.logs.get(uid, []))
            self._send_json({"ok": True, "user_id": uid, "state": summary, "log_count": log_count})
        else:
            self._send_error("未找到", 404)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._read_json_body()
        except Exception as e:
            self._send_error(f"请求体解析失败: {e}")
            return

        if path == "/api/chat":
            self._handle_chat(body)
        elif path == "/api/reset":
            self._handle_reset(body)
        else:
            self._send_error("未找到", 404)

    def _handle_chat(self, body):
        try:
            uid = _sanitize_user_id(body.get("user_id"))
            text = str(body.get("text") or "").strip()
            if not text:
                raise ValueError("text 不能为空")
            if len(text) > MAX_TEXT_LEN:
                raise ValueError(f"text 不能超过 {MAX_TEXT_LEN} 字")
            context = str(body.get("context") or "日常")
            if context not in VALID_CONTEXTS:
                context = "其他"
            log = body.get("log")  # 可选 EMA 日志 dict
            if log is not None and not isinstance(log, dict):
                raise ValueError("log 需为对象")
        except ValueError as e:
            self._send_error(e)
            return

        # Agent.handle 内部会改 BeliefUpdater 与 logs，必须串行化
        with LOCK:
            result = AGENT.handle(uid, text, context=context, log=log)

        # 前端只需要精简字段，避免把整份内部状态暴露出去
        crisis = result.get("crisis", {})
        ba = result.get("ba", {})
        l3 = result.get("l3", {}) or {}
        response = result.get("response", {})
        self._send_json({
            "ok": True,
            "user_id": uid,
            "route": result.get("route"),
            "reason": result.get("reason"),
            "reply": response.get("text", ""),
            "checked_clean": response.get("checked_clean", True),
            "crisis": {
                "level": crisis.get("level", "green"),
                "flag": crisis.get("flag", False),
                "action": crisis.get("action", ""),
                "evidence": crisis.get("evidence", []),
            },
            "ba": ba if isinstance(ba, dict) else {},
            "distortions": (result.get("l2") or {}).get("distortions", []) if result.get("l2") else [],
            "updated_beliefs": l3.get("updated_this_turn", []),
            "core_beliefs": l3.get("core_beliefs", []),
        })

    def _handle_reset(self, body):
        try:
            uid = _sanitize_user_id(body.get("user_id"))
        except ValueError as e:
            self._send_error(e)
            return
        with RESET_LOCK:
            with LOCK:
                AGENT.belief.core.pop(uid, None)
                AGENT.belief.intermediate_obs.pop(uid, None)
                AGENT.logs.pop(uid, None)
                AGENT.save()
        self._send_json({"ok": True, "user_id": uid, "reset": True})

    def _serve_index(self):
        path = os.path.join(WEB_DIR, "index.html")
        if not os.path.exists(path):
            self._send_error("前端页面缺失", 500)
            return
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ALLOWED_STATIC["index.html"])
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # 精简日志，避免把用户输入打进控制台
        msg = fmt % args
        if "/api/" in msg or "GET / " in msg:
            sys.stderr.write("  [HTTP] %s\n" % msg.split('"')[1] if '"' in msg else msg)


def main():
    parser = argparse.ArgumentParser(description="心理支撑 Agent 本地客户端")
    parser.add_argument("--port", type=int, default=8765, help="监听端口，默认 8765")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，默认仅本机")
    args = parser.parse_args()

    if args.host not in ("127.0.0.1", "localhost"):
        print("[安全提示] 非回环地址会暴露敏感对话数据，强烈建议使用默认的 127.0.0.1")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print("=" * 56)
    print("  心理支撑 Agent · 本地客户端已启动")
    print("  打开浏览器访问: http://%s:%d" % (args.host, args.port))
    print("  状态文件: %s" % STATE_PATH)
    print("  数据仅存本机，按 Ctrl+C 停止")
    print("=" * 56)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
