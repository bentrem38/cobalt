"""
Checks the assistant client and prompt against a fake Ollama server (no model needed).
Run from the repository root:   python -m pytest tests/test_assistant.py -q
"""
import fake_ollama
import pytest

from cobalt.assistant.llm import OllamaClient, OllamaError, model_present
from cobalt.assistant.prompt import BASE, build_messages, system_prompt
from cobalt.schema import UNSPEC


@pytest.fixture(scope="module")
def url():
    server, address = fake_ollama.start()
    yield address
    server.shutdown()


def test_no_settings_gives_plain_prompt():
    assert system_prompt({}) == BASE
    assert system_prompt({"length": UNSPEC}) == BASE


def test_settings_become_instructions():
    p = system_prompt({"length": "short", "emoji": "avoid", "format": UNSPEC})
    assert "short" in p and "emojis" in p and "bullet" not in p
    msgs = build_messages({"length": "short"}, "Hi")
    assert msgs[0]["role"] == "system" and msgs[1] == {"role": "user", "content": "Hi"}


def test_chat_strips_thinking_and_sends_think_flag(url):
    judge = OllamaClient("qwen3:32b", base_url=url, think=False)
    out = judge.chat([{"role": "user", "content": "You are grading ..."}])
    assert out.startswith("{") and "<think>" not in out
    assert fake_ollama.LOG[-1]["think"] is False
    plain = OllamaClient("llama3.1:8b", base_url=url)
    plain.chat([{"role": "user", "content": "Hi"}])
    assert "think" not in fake_ollama.LOG[-1]
    assert fake_ollama.LOG[-1]["options"]["temperature"] == 0.0


def test_model_lookup(url):
    available = OllamaClient("x", base_url=url).available_models()
    assert model_present("llama3.1:8b", available) and not model_present("mistral", available)


def test_unreachable_server_explains_how_to_start():
    with pytest.raises(OllamaError, match="ollama serve"):
        OllamaClient("x", base_url="http://127.0.0.1:9", timeout=2).available_models()
