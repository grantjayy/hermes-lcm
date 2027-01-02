"""A user message that the host saves with a shorter text than it sent.

The host adds a note for the model to a background notice. It sends the text
with the note, saves the text without it, and keeps the sent text in
``api_content``. The engine stores the message as it was sent. After a
compaction the host continues with the saved form of the same message.
"""

import json

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

SESSION_ID = "20260101_000000_notice01"
NOTE = "\n\n[Check these results against your last answer.]"
FIRST_STAMP = 1_700_000_000.0


@pytest.fixture
def engine(tmp_path, monkeypatch):
    import hermes_lcm.escalation as esc

    monkeypatch.setattr(
        esc,
        "_call_llm_for_summary",
        lambda prompt, max_tokens, model="": "Mock summary.\nExpand for details about: earlier turns",
    )
    config = LCMConfig()
    config.fresh_tail_count = 4
    config.leaf_chunk_tokens = 100
    config.database_path = str(tmp_path / "lcm_notice.db")
    e = LCMEngine(config=config)
    e.on_session_start(SESSION_ID, platform="cli")
    e.context_length = 200000
    e.threshold_tokens = int(200000 * config.context_threshold)
    try:
        yield e
    finally:
        e.shutdown()


def _turn(number, *, notice=False):
    text = f"Notice {number}: " + "x" * 200 if notice else f"Question {number}: " + "x" * 200
    stamp = FIRST_STAMP + number * 10
    return [
        {"role": "user", "content": text + NOTE if notice else text, "timestamp": stamp},
        {"role": "assistant", "content": f"Answer {number}: " + "y" * 200, "timestamp": stamp + 1},
    ]


def _history(numbers, notices=()):
    return [message for number in numbers for message in _turn(number, notice=number in notices)]


def _as_saved(messages):
    """The list as the host loads it again: the note is only in ``api_content``."""
    saved = []
    for message in messages:
        content = message["content"]
        if message["role"] == "user" and content.endswith(NOTE):
            message = {**message, "content": content.removesuffix(NOTE), "api_content": content}
        saved.append(dict(message))
    return saved


def _stored(engine):
    return engine._store.get_session_messages(SESSION_ID)


def _leaf_sources(engine):
    return [
        store_id
        for node in engine._dag.get_session_nodes(SESSION_ID)
        if node.source_type == "messages"
        for store_id in node.source_ids
    ]


def test_two_compactions_link_every_message_and_store_no_second_copy(engine):
    system = {"role": "system", "content": "You are a helpful assistant."}
    first = [system, *_history(range(10), notices={3, 8, 9})]
    compressed = engine.compress(first)
    assert len(_stored(engine)) == 21

    second = [*_as_saved(compressed), *_history(range(10, 20), notices={12})]
    engine.compress(second)

    rows = _stored(engine)
    assert len(rows) == 41
    sources = _leaf_sources(engine)
    assert len(sources) == len(set(sources))
    # Everything in front of the newest four messages is summarized and linked.
    assert sorted(sources) == [row["store_id"] for row in rows if row["role"] != "system"][:36]


def test_saved_form_maps_to_the_row_that_was_sent(engine):
    history = _history(range(5), notices={2})
    engine._ingest_messages(history)
    saved = _as_saved(history)

    mapped = engine._get_store_id_map_for_messages(saved)

    assert [mapped.get(id(message)) for message in saved] == [row["store_id"] for row in _stored(engine)]


def test_a_late_second_copy_does_not_hide_the_messages_before_it(engine):
    """Stores from before the fix hold the notice twice: as sent, and later as saved."""
    history = _history(range(5), notices={2})
    engine._ingest_messages(history)
    saved = _as_saved(history)
    engine._store.append_batch(SESSION_ID, [saved[4]], [1])

    mapped = engine._get_store_id_map_for_messages(saved)

    assert [mapped.get(id(message)) for message in saved] == [row["store_id"] for row in _stored(engine)][:10]


def test_a_message_stored_as_saved_still_matches(engine):
    """Text that is added only for the request is not in the message that the engine stores."""
    history = _history(range(5))
    engine._ingest_messages(history)
    loaded = [dict(message) for message in history]
    loaded[4]["api_content"] = loaded[4]["content"] + "\n\n<memory>Recalled for this turn.</memory>"

    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages(loaded)

    assert len(_stored(engine)) == 10
    assert len(engine._get_store_id_map_for_messages(loaded)) == 10


def test_restart_does_not_store_the_saved_form_again(engine):
    history = _history(range(6), notices={2, 5})
    engine._ingest_messages(history)

    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages([*_as_saved(history), *_history([6])])

    rows = _stored(engine)
    assert len(rows) == 14
    assert rows[-2]["content"].startswith("Question 6: ")


def test_the_same_notice_again_is_a_new_message(engine):
    """A repeated text with its own timestamp is stored, in whichever form it comes."""
    history = _history(range(6), notices={5})
    engine._ingest_messages(history)
    again = {**history[10], "timestamp": FIRST_STAMP + 900}

    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages([*_as_saved(history), *_as_saved([again])])

    assert len(_stored(engine)) == 13


def test_a_new_turn_with_the_words_of_an_old_one_is_stored(engine):
    """Only the timestamp tells them apart, and the old turn is not in the list."""
    old = _turn(3, notice=True)
    engine._ingest_messages(old)
    new = [{**message, "timestamp": message["timestamp"] + 900} for message in old]

    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages(_as_saved(new))

    assert len(_stored(engine)) == 4


def test_a_repeated_notice_is_linked_to_its_own_row(engine):
    old = [*_history([1]), _turn(3, notice=True)[0]]
    engine._ingest_messages(old)
    repeated = {**old[-1], "timestamp": FIRST_STAMP + 900}
    loaded = _as_saved([*old[:2], repeated, *_history([95])])

    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages(loaded)

    row = next(row for row in _stored(engine) if row["observed_at"] == FIRST_STAMP + 900)
    assert engine._get_store_id_map_for_messages(loaded)[id(loaded[2])] == row["store_id"]


def test_a_notice_that_was_sent_with_recalled_text_matches(engine):
    """Three texts: saved, with the note (stored), and with the note and the recalled text (sent)."""
    history = _history(range(10), notices={9})
    compressed = engine.compress(history)
    loaded = _as_saved(compressed)
    notice = next(message for message in loaded if "api_content" in message)
    notice["api_content"] += "\n\n<memory>Recalled for this turn.\n\nMore.</memory>"

    engine.on_session_start(SESSION_ID, platform="cli")
    engine.compress([*loaded, *_history(range(10, 20))])

    rows = _stored(engine)
    assert len(rows) == 40
    assert sorted(_leaf_sources(engine)) == [row["store_id"] for row in rows][:36]


def test_an_edited_message_with_the_same_timestamp_is_stored(engine):
    """A platform can deliver an edit with the timestamp of the first send."""
    history = _history(range(5))
    engine._ingest_messages(history)
    edited = [dict(message) for message in history]
    edited[8]["content"] += "\n\nAnd one more thing."
    edited[8]["api_content"] = edited[8]["content"] + "\n\n<memory>Recalled.</memory>"

    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages(edited)

    assert any(row["content"].endswith("And one more thing.") for row in _stored(engine))


def test_a_redacted_notice_matches_its_stored_row(engine):
    engine._config.sensitive_patterns_enabled = True
    history = _history(range(5), notices={2})
    history[4]["content"] = "Notice with password=hunter2hunter2 in it." + NOTE
    engine._ingest_messages(history)
    assert "hunter2hunter2" not in json.dumps(_stored(engine))

    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages(_as_saved(history))

    assert len(_stored(engine)) == 10


def _silent(messages):
    """Every answer has the same words, as in a chat that mostly has nothing to report."""
    return [{**message, "content": "[SILENT]"} if message["role"] == "assistant" else message for message in messages]


def test_a_reload_is_not_stored_again_when_the_first_answer_repeats_the_last(engine):
    """The host lists a message that arrived during a reply at its time of arrival. The store holds it after the reply.

    So the list as a whole is no copy of the stored tail. Its first answer alone looks like one.
    """
    history = _silent(_history(range(12)))[1:]
    arrived_during_a_reply = history.pop(11)
    engine._ingest_messages(history[:-2])
    engine._ingest_messages([*history[:-2], arrived_during_a_reply, *history[-2:]])
    stored = [row["content"] for row in _stored(engine)]
    assert len(stored) == 23 and stored[0] == stored[-1]

    reloaded = [*history[:11], arrived_during_a_reply, *history[11:]]
    kept = {"role": "user", "content": "[Current user objective preserved from compacted history]\nFix the report."}
    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages([kept, *reloaded, *_turn(12)])

    assert [row["content"] for row in _stored(engine)] == [*stored, *(message["content"] for message in _turn(12))]


@pytest.mark.parametrize("first_answer_repeats_the_last", [True, False])
@pytest.mark.parametrize("role", ["user", "tool"])
def test_a_new_message_that_quotes_a_summary_is_stored_after_a_reload(engine, role, first_answer_repeats_the_last):
    """Only what stands in front of the chat is a summary of LCM."""
    quote = "It says:\n[Recent Summary (d0, node 1)]\nAll done.\n[Expand for details: x]\n\nKeep ticket 42 open."
    history = _silent(_history(range(12)))[1:]
    engine._ingest_messages(history)
    shown = history[-1:] if first_answer_repeats_the_last else history
    fresh = [*_turn(12), *_turn(13), *_turn(14)]
    if role == "user":
        fresh[0]["content"] = quote
    else:
        call = {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
        fresh[1:1] = [
            {"role": "assistant", "content": "", "tool_calls": [call], "timestamp": fresh[0]["timestamp"] + 1},
            {"role": "tool", "content": quote, "tool_call_id": "call_1", "timestamp": fresh[0]["timestamp"] + 2},
        ]

    kept = {"role": "user", "content": "[Current user objective preserved from compacted history]\nFix the report."}
    for _ in range(2):
        engine.on_session_start(SESSION_ID, platform="cli")
        engine._ingest_messages([kept, *shown, *fresh])

    assert [row["content"] for row in _stored(engine)] == [message["content"] for message in [*history, *fresh]]


def test_a_frontier_past_the_first_message_of_the_chat_is_put_back(engine):
    """A wrong match can leave it there. Every later match would then start too far, too."""
    history = _silent(_history(range(20)))
    engine._ingest_messages(history)
    rows = [row["store_id"] for row in _stored(engine)]
    engine._last_compacted_store_id = rows[9]

    engine.compress(history)

    linked = _leaf_sources(engine)
    assert len(linked) > 10
    assert linked == rows[:len(linked)]
    assert engine._last_compacted_store_id == linked[-1]


def test_a_leaf_without_stored_rows_leaves_the_frontier(engine, monkeypatch):
    engine._ingest_messages(_history(range(2)))
    frontier = _stored(engine)[-1]["store_id"]
    engine._last_compacted_store_id = frontier
    monkeypatch.setattr(engine, "_get_store_id_map_for_messages", lambda messages: {})

    engine.compress(_history(range(2, 20)))

    assert engine._dag.get_session_nodes(SESSION_ID)
    assert engine._last_compacted_store_id == frontier
