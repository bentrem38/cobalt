"""A tiny stand-in for an Ollama server, used by the tests (no model needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

LOG = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"models": [{"name": "llama3.1:8b"}, {"name": "qwen3:32b"}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        LOG.append(payload)
        msgs = payload["messages"]
        if "You are grading" in msgs[-1]["content"]:
            text = '<think>hmm</think>{"formality": "neutral", "edit_mode": "n/a"}'
        else:
            system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
            n = 20 if "short" in system else 300 if "detailed" in system else 150
            text = " ".join(["word"] * n)
        self._send({"message": {"role": "assistant", "content": text}})


def start():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
