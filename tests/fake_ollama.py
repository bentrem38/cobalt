"""A tiny stand-in for an Ollama server, used by the tests (no model needed).

The fake assistant follows the instructions in its system prompt exactly, and marks
its tone and editing behaviour with words the fake judge reads back:
    short -> 20 words, detailed -> 500 words, otherwise 160 words
    bullets -> three bullet lines; emojis -> one emoji
    casual/formal -> CASUAL/FORMAL; feedback only/rewrite -> FEEDBACK/REWRITE
The fake judge answers from those marker words. Requests are logged in LOG.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

LOG = []


def fake_assistant(system):
    n = 20 if "short" in system else 500 if "detailed" in system else 160
    words = ["word"] * n
    markers = [m for m, cue in (("CASUAL", "casual"), ("FORMAL", "formal"),
                                ("FEEDBACK", "feedback"), ("REWRITE", "Rewrite")) if cue in system]
    words[:len(markers)] = markers    # each marker takes its own word, so none overwrites another
    text = " ".join(words)
    if "bulleted" in system:
        text += "\n- one\n- two\n- three"
    if "Include some emojis" in system:
        text += " \U0001F389"
    return text


def fake_judge(response):
    formality = "casual" if "CASUAL" in response else "formal" if "FORMAL" in response else "neutral"
    edit = "feedback_only" if "FEEDBACK" in response else "rewrite" if "REWRITE" in response else "n/a"
    return f'<think>hmm</think>{{"formality": "{formality}", "edit_mode": "{edit}"}}'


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
        last = msgs[-1]["content"]
        if "You are grading" in last:
            response = last.split("The assistant's response:\n<<<", 1)[-1]
            text = fake_judge(response)
        else:
            system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
            text = fake_assistant(system)
        self._send({"message": {"role": "assistant", "content": text}})


def start():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
