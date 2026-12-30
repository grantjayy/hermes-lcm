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


def test_a_redacted_notice_matches_its_stored_row(engine):
    engine._config.sensitive_patterns_enabled = True
    history = _history(range(5), notices={2})
    history[4]["content"] = "Notice with password=hunter2hunter2 in it." + NOTE
    engine._ingest_messages(history)
    assert "hunter2hunter2" not in json.dumps(_stored(engine))

    engine.on_session_start(SESSION_ID, platform="cli")
    engine._ingest_messages(_as_saved(history))

    assert len(_stored(engine)) == 10


def test_a_leaf_without_stored_rows_leaves_the_frontier(engine, monkeypatch):
    engine._ingest_messages(_history(range(2)))
    frontier = _stored(engine)[-1]["store_id"]
    engine._last_compacted_store_id = frontier
    monkeypatch.setattr(engine, "_get_store_id_map_for_messages", lambda messages: {})

    engine.compress(_history(range(20)))

    assert engine._dag.get_session_nodes(SESSION_ID)
    assert engine._last_compacted_store_id == frontier
