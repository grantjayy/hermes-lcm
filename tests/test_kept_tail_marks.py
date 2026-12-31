"""Hermes learns from compress() which returned messages replace rows that it already stored.

Hermes counts the messages marked ``_compaction_tail`` and retires that many of its newest old rows. Too few
marks leave each kept message stored and shown twice; one mark too many retires a message without a copy.
"""

import copy

import pytest

from hermes_lcm import engine as lcm_engine
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

KEPT = 4


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **_: ("Checks done.", 1))
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"), fresh_tail_count=KEPT, leaf_chunk_tokens=1,
        dynamic_leaf_chunk_enabled=False, threshold_full_sweep_enabled=False,
    )
    instance = LCMEngine(config, hermes_home=str(tmp_path / "home"))
    instance.on_session_start("chat", conversation_id="chat", platform="cli", context_length=200_000)
    try:
        yield instance
    finally:
        instance.shutdown()


def _history():
    messages = []
    for turn in range(4):
        call = {"id": f"call-{turn}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
        messages += [
            {"role": "user", "content": f"Check {turn}. " + "detail " * 50, "message_uid": f"user-{turn}"},
            {"role": "assistant", "content": "", "tool_calls": [call], "message_uid": f"call-{turn}"},
            {"role": "tool", "content": f"Output {turn}", "tool_call_id": f"call-{turn}", "message_uid": f"tool-{turn}"},
            {"role": "assistant", "content": f"Result {turn}", "message_uid": f"reply-{turn}"},
        ]
    return messages


def _marked(messages):
    return [message.get("message_uid") for message in messages if message.get("_compaction_tail")]


def test_every_kept_message_is_marked_and_the_summary_is_not(engine):
    compressed = engine.compress(_history(), current_tokens=100_000)

    assert engine.last_compression_status == "compacted"
    assert _marked(compressed) == ["user-3", "call-3", "tool-3", "reply-3"]
    assert not compressed[0].get("_compaction_tail")


def test_a_message_that_lcm_changed_ends_the_marks(engine):
    history = _history()
    # LCM removes internal reasoning blocks from what it returns, so this is not the stored message anymore.
    history[-3]["content"] = [
        {"type": "thinking", "thinking": "private"}, {"type": "text", "text": "Looking."},
    ]

    compressed = engine.compress(copy.deepcopy(history), current_tokens=100_000)

    kept = {message.get("message_uid"): message for message in compressed}
    assert kept["call-3"]["content"] != history[-3]["content"]
    assert "user-3" in kept
    assert _marked(compressed) == ["tool-3", "reply-3"]


def test_a_history_that_stays_as_it_is_gets_no_marks(engine):
    history = _history()[-KEPT:]

    assert _marked(engine.compress(history, current_tokens=100)) == []
