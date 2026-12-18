"""
prompt.py - turns the settings chosen by a memory condition into the assistant's prompt.

Every condition gives the assistant the same thing: a system prompt, plus the user's
current message. The only difference between conditions is the list of saved
preferences in the system prompt:

    You are a helpful assistant.

    Saved preferences for this response:
    - Keep your response short: a few sentences at most.
    - Do not use any emojis.

With no settings (the no-memory condition), the system prompt is just the first line,
and the assistant has only what the message itself says.

The assistant model is never trained or changed; only this prompt differs.
"""
from cobalt.schema import CONCEPTS, UNSPEC

BASE = "You are a helpful assistant."

INSTRUCTION = {
    ("length", "short"): "Keep your response short: a few sentences at most.",
    ("length", "detailed"): "Give a long, detailed and thorough response.",
    ("format", "bullets"): "Format your response as a bulleted list.",
    ("format", "prose"): "Write in paragraphs. Do not use bullet points or numbered lists.",
    ("formality", "formal"): "Use a formal, professional tone.",
    ("formality", "casual"): "Use a casual, relaxed tone.",
    ("emoji", "use"): "Include some emojis.",
    ("emoji", "avoid"): "Do not use any emojis.",
    ("edit_mode", "feedback_only"): "Give feedback and suggestions only. Do not rewrite the user's text.",
    ("edit_mode", "rewrite"): "Rewrite the user's text in full.",
}


def instructions(settings):
    """The instruction lines for every concept with a value, in a fixed order."""
    return [INSTRUCTION[(c, settings[c])] for c in CONCEPTS
            if settings.get(c, UNSPEC) != UNSPEC]


def system_prompt(settings):
    """The base line, plus the list of saved preferences when there are any."""
    lines = instructions(settings or {})
    if not lines:
        return BASE
    return BASE + "\n\nSaved preferences for this response:\n" + "\n".join(f"- {s}" for s in lines)


def build_messages(settings, user_message):
    """The full chat for one turn: system prompt with the settings, then the message."""
    return [{"role": "system", "content": system_prompt(settings)},
            {"role": "user", "content": user_message}]
