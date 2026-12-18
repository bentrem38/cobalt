"""
llm.py - a small client for a local Ollama server, used for both the assistant and
the judge. Standard library only.

It uses Ollama's own chat API (not the OpenAI-compatible one) because that API can
turn off "thinking" for models such as Qwen3, which otherwise write out long reasoning
before answering. Any leftover <think>...</think> block is removed from the reply.

The server address comes from the COBALT_OLLAMA_URL environment variable, default
http://localhost:11435 (your own server, kept apart from the shared one on 11434).

    from cobalt.assistant.llm import OllamaClient
    llm = OllamaClient("llama3.1:8b")
    llm.chat([{"role": "user", "content": "Hi"}])
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:11435"
# Response length caps, shared by calibration and the experiment so both see the same model behaviour
ASSISTANT_MAX_TOKENS = 1500
JUDGE_MAX_TOKENS = 200
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class OllamaError(RuntimeError):
    """The server is unreachable, refused a request, or never answered."""


class OllamaClient:
    """One model on one Ollama server. The same class serves as assistant and judge."""
    def __init__(self, model, base_url=None, think=None, temperature=0.0, max_tokens=ASSISTANT_MAX_TOKENS,
                 seed=0, timeout=600, retries=2):
        """think: None leaves the model's default; False turns thinking off (Qwen3 judge).
        temperature 0 and a fixed seed make responses repeatable."""
        self.model = model
        self.base_url = (base_url or os.environ.get("COBALT_OLLAMA_URL") or DEFAULT_URL).rstrip("/")
        self.think, self.temperature, self.max_tokens = think, temperature, max_tokens
        self.seed, self.timeout, self.retries = seed, timeout, retries

    def _request(self, path, payload=None):
        """GET (no payload) or POST JSON to the server; returns the decoded JSON reply."""
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}{path}", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def available_models(self):
        """Names of the models pulled on the server; a clear error if it is not running."""
        try:
            return [m["name"] for m in self._request("/api/tags").get("models", [])]
        except (urllib.error.URLError, OSError) as e:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url} ({e}). Start your server first:\n"
                f"  OLLAMA_HOST=127.0.0.1:{self.base_url.rsplit(':', 1)[-1]} ollama serve") from e

    def chat(self, messages):
        """Sends a chat (list of {role, content}) and returns the reply text.

        Uses Ollama's native /api/chat with streaming off. num_predict caps the reply
        length. Connection errors are retried with a growing pause; an HTTP error (for
        example an unknown model) is raised at once, since retrying cannot fix it.
        """
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": self.temperature, "seed": self.seed,
                               "num_predict": self.max_tokens}}
        if self.think is not None:
            payload["think"] = self.think
        last = None
        for attempt in range(self.retries + 1):
            try:
                out = self._request("/api/chat", payload)
                text = out.get("message", {}).get("content", "")
                return THINK_RE.sub("", text).strip()   # drop any reasoning block
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")
                raise OllamaError(f"Ollama refused the request for {self.model}: {e.code} {body}") from e
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                last = e
                time.sleep(2 * (attempt + 1))
        raise OllamaError(f"No answer from {self.model} at {self.base_url}: {last}")


def model_present(name, available):
    """True if the model is pulled; 'llama3.1:8b' also matches 'llama3.1:8b-instruct...' tags,
    and a name without a tag matches ':latest'."""
    if ":" not in name:
        name += ":latest"
    return any(a == name or a.startswith(name) for a in available)
