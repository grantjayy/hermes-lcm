"""Regression tests for the LCM re-ingest duplication bug.

A fresh context-engine instance bound to an existing session receives the
whole Hermes transcript on its first ``ingest()``.  When the incoming replay
does not align exactly with the stored tail (whitespace differences, an earlier
partial replay already in the store, reordered parallel tool results, gateway
notification turns at different positions), the old code fell through to
"persisted ambiguous delta" with ``cursor=0`` and wrote the entire transcript
again.

The fixture is synthetic and scrubbed; it keeps only those structural features.
"""

import json
import sqlite3
from pathlib import Path

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "reingest_duplication.json"
SESSION_ID = "reingest-duplication-session"


def _fixture() -> dict:
    """The fixture, with a host timestamp on every user message and every assistant text.

    A new engine on a stored session gets the transcript that Hermes loaded
    from its session database, where each message carries its stored
    timestamp, and a replayed copy carries the same timestamp. The fixture file
    holds no timestamps, so they are added here, one for each role and text.
    The stored "ok " and the replayed "ok" are the same message.
    """
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    timestamps: dict[tuple[str, str], float] = {}
    for part in ("stored", "stored_duplicate", "replay"):
        for message in data[part]:
            if message["role"] == "user" or (message["role"] == "assistant" and not message.get("tool_calls")):
                key = (message["role"], message["content"].strip())
                message["timestamp"] = timestamps.setdefault(key, 1_795_000_000.0 + 60.0 * len(timestamps))
    return data


def _without_timestamps(messages: list[dict]) -> list[dict]:
    return [{key: value for key, value in message.items() if key != "timestamp"} for message in _copy(messages)]


def _copy(messages: list[dict]) -> list[dict]:
    return json.loads(json.dumps(messages))


def _config(tmp_path: Path) -> LCMConfig:
    return LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        large_output_externalization_path=str(tmp_path / "externalized"),
    )


def _start(engine: LCMEngine) -> LCMEngine:
    engine.on_session_start(
        SESSION_ID,
        platform="cli",
        conversation_id="reingest-duplication-conversation",
        context_length=200_000,
    )
    return engine


def _close(engine: LCMEngine) -> None:
    engine._store.close()
    engine._dag.close()
    engine._lifecycle.close()


def _seed(tmp_path: Path, messages: list[dict]) -> int:
    """Seed a durable session through the real ingest path, then restart."""
    engine = _start(LCMEngine(config=_config(tmp_path), hermes_home=str(tmp_path / "home")))
    try:
        engine._ingest_messages(_copy(messages))
        return engine._store.get_session_count(SESSION_ID)
    finally:
        _close(engine)


def _replay_engine(tmp_path: Path) -> LCMEngine:
    """A fresh instance on an existing session (gateway restart / cache eviction)."""
    return _start(LCMEngine(config=_config(tmp_path), hermes_home=str(tmp_path / "home")))


def _rows(engine: LCMEngine) -> list[dict]:
    return engine._store.get_session_messages(SESSION_ID, limit=10_000)


def _contents(engine: LCMEngine, role: str | None = None) -> list[str]:
    return [
        row["content"]
        for row in _rows(engine)
        if role is None or row["role"] == role
    ]


def _stored_with_earlier_replay() -> list[dict]:
    data = _fixture()
    return _copy(data["stored"]) + _copy(data["stored_duplicate"])


def _reconciliation(engine: LCMEngine) -> dict:
    return engine.get_status()["ingest_reconciliation"]


# -- a. full reproduction ----------------------------------------------------


def test_full_replay_after_restart_persists_no_duplicate_rows(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]))

        assert _reconciliation(engine)["reason"] == "persisted multiset delta"
        reconciliation = _reconciliation(engine)
        assert reconciliation["incoming"] == len(data["replay"])
        assert reconciliation["already_stored"] == len(data["replay"])
        assert reconciliation["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
        assert engine._ingest_cursor == len(data["replay"])
    finally:
        _close(engine)


# -- b. whitespace-only differences ------------------------------------------


def test_whitespace_only_replay_difference_persists_nothing(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    replay = _copy(data["stored"])
    replay[11]["content"] = "ok"  # stored row is "ok " (live trailing space)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(replay)

        assert _reconciliation(engine)["reason"] == "persisted multiset delta"
        assert _reconciliation(engine)["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


# -- c. reordered parallel tool results -------------------------------------


def test_reordered_parallel_tool_results_persist_nothing(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    replay = _copy(data["stored"])
    beta = next(i for i, row in enumerate(replay) if row.get("tool_call_id") == "call_beta")
    gamma = next(i for i, row in enumerate(replay) if row.get("tool_call_id") == "call_gamma")
    replay[beta], replay[gamma] = replay[gamma], replay[beta]

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(replay)

        assert _reconciliation(engine)["reason"] == "persisted multiset delta"
        assert _reconciliation(engine)["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


# -- d. stored history already contains an earlier partial replay ------------


def test_earlier_duplicate_replay_in_store_does_not_grow(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    for _ in range(2):
        engine = _replay_engine(tmp_path)
        try:
            engine._ingest_messages(_copy(data["replay"]))
            assert _reconciliation(engine)["reason"] == "persisted multiset delta"
            assert _reconciliation(engine)["persisted"] == 0
            assert engine._store.get_session_count(SESSION_ID) == seeded
        finally:
            _close(engine)


# -- e. genuinely new tail --------------------------------------------------


def test_replay_plus_three_new_messages_persists_exactly_three(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    new_messages = [
        {"role": "user", "content": "new tail question"},
        {"role": "assistant", "content": "new tail answer"},
        {"role": "user", "content": "new tail follow-up"},
    ]
    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]) + _copy(new_messages))

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["persisted"] == len(new_messages)
        assert reconciliation["already_stored"] == len(data["replay"])
        assert engine._store.get_session_count(SESSION_ID) == seeded + len(new_messages)
        assert _contents(engine)[-len(new_messages):] == [m["content"] for m in new_messages]
        assert _contents(engine).count("new tail question") == 1
        assert _contents(engine).count("new tail answer") == 1
        assert _contents(engine).count("new tail follow-up") == 1
        assert engine._ingest_cursor == len(data["replay"]) + len(new_messages)
    finally:
        _close(engine)


def test_session_end_multiset_delta_is_stored_but_not_reported_as_a_verified_save(tmp_path):
    """A session end reports a complete save only for rows it appended or verified.

    After a restart the multiset difference stores only the new tail. The
    replayed rows it matched were neither appended by this flush nor verified
    as a stored prefix, so the result must not claim a complete save.
    """
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    new_messages = [
        {"role": "user", "content": "new tail question"},
        {"role": "assistant", "content": "new tail answer"},
        {"role": "user", "content": "new tail follow-up"},
    ]
    engine = _replay_engine(tmp_path)
    try:
        result = engine.on_session_end(SESSION_ID, _copy(data["replay"]) + _copy(new_messages))

        assert _reconciliation(engine)["reason"] == "persisted multiset delta"
        assert engine._store.get_session_count(SESSION_ID) == seeded + len(new_messages)
        assert _contents(engine)[-len(new_messages):] == [m["content"] for m in new_messages]
        assert (result.ok, result.stage, result.reason) == (False, "raw", "not_verified")
    finally:
        _close(engine)


# -- f. legitimate repeats --------------------------------------------------


def test_repeated_short_user_message_is_still_stored_twice(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)
    assert [c.strip() for c in _contents(_replay_engine(tmp_path), role="user")].count("ok") == 1

    replay = _copy(data["replay"]) + [
        {"role": "assistant", "content": "second confirmation reply"},
        {"role": "user", "content": "ok"},
    ]

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(replay)

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert [c.strip() for c in _contents(engine, role="user")].count("ok") == 2
        assert _contents(engine).count("second confirmation reply") == 1
    finally:
        _close(engine)


# -- g. idempotence ---------------------------------------------------------


def test_same_replay_ingested_twice_persists_nothing_the_second_time(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]))
        assert engine._store.get_session_count(SESSION_ID) == seeded

        engine._ingest_messages(_copy(data["replay"]))
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)

    # A second brand-new instance must reach the same conclusion.
    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]))
        assert _reconciliation(engine)["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


# -- h. compacted session: summary scaffold prefix + durable fresh tail ------


def _summary_scaffold() -> dict:
    return {
        "role": "user",
        "content": (
            "[Recent Summary (d0, node 7)]\n# Session summary: synthetic\n"
            "[Expand for details: lcm_expand(node_id=7)]"
        ),
    }


def test_scaffold_prefix_replay_of_durable_tail_persists_nothing(tmp_path):
    data = _fixture()
    seeded = _seed(tmp_path, _stored_with_earlier_replay())

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([_summary_scaffold()] + _copy(data["replay"]))

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "skipped scaffold-only prefix; persisted multiset delta"
        assert reconciliation["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


def test_scaffold_prefix_replay_plus_new_messages_persists_only_new(tmp_path):
    data = _fixture()
    seeded = _seed(tmp_path, _stored_with_earlier_replay())
    new = [
        {"role": "user", "content": "scaffold new question"},
        {"role": "assistant", "content": "scaffold new answer"},
    ]

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([_summary_scaffold()] + _copy(data["replay"]) + _copy(new))

        assert _reconciliation(engine)["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine)[-2:] == ["scaffold new question", "scaffold new answer"]
        assert not any("Recent Summary" in (c or "") for c in _contents(engine))
    finally:
        _close(engine)


# -- i. the earlier partial replay sits inside the history --------------------


def test_earlier_replay_inside_the_history_persists_nothing(tmp_path):
    """A replay is written when it happens, so later rows of the conversation follow it."""
    data = _fixture()
    earlier_replay_after_rows = 11  # the earlier replay covers the rows up to "beta ok, gamma failed"
    stored = (
        _copy(data["stored"][:earlier_replay_after_rows])
        + _copy(data["stored_duplicate"])
        + _copy(data["stored"][earlier_replay_after_rows:])
    )
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]))

        assert _reconciliation(engine)["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


# -- j. a host that does not stamp user messages -----------------------------


def test_replay_without_host_timestamps_loses_nothing_and_repeats_no_provider_row(tmp_path):
    """Without a timestamp, text that no stored neighbor proves is stored again.

    That is the price of never dropping a message that only looks like a copy.
    Rows with a provider id are still stored once, and nothing is lost.
    """
    data = _fixture()
    stored = _without_timestamps(data["stored"] + data["stored_duplicate"])
    replay = _without_timestamps(data["replay"]) + [{"role": "user", "content": "ok"}]
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(replay))

        added = _rows(engine)[seeded:]
        assert all(row["role"] != "tool" and not row.get("tool_calls") for row in added)
        assert [c.strip() for c in _contents(engine, role="user")].count("ok") >= 2
        stored_contents = {(row["role"], (row["content"] or "").strip()) for row in _rows(engine)}
        assert all((m["role"], (m.get("content") or "").strip()) in stored_contents for m in replay)
    finally:
        _close(engine)


# -- k. the save of the new messages fails ------------------------------------


def _compress(engine: LCMEngine, messages: list[dict]) -> None:
    with pytest.raises(sqlite3.OperationalError, match="locked"):
        engine.compress(messages)


@pytest.mark.parametrize("failures", [1, 2])
@pytest.mark.parametrize(
    "failing_save",
    [LCMEngine.should_compress_preflight, LCMEngine.ingest, _compress],
    ids=["turn start", "turn end", "compaction"],
)
def test_failed_save_does_not_make_the_next_one_store_the_history_again(tmp_path, failing_save, failures):
    data = _fixture()
    seeded = _seed(tmp_path, _stored_with_earlier_replay())
    messages = _copy(data["replay"]) + [{"role": "user", "content": "new question"}]

    engine = _replay_engine(tmp_path)
    try:
        engine._store.connection.execute("PRAGMA busy_timeout=0")
        other_writer = sqlite3.connect(tmp_path / "lcm.db", isolation_level=None)
        other_writer.execute("BEGIN IMMEDIATE")
        for _ in range(failures):
            failing_save(engine, _copy(messages))
        other_writer.close()
        assert engine._store.get_session_count(SESSION_ID) == seeded

        messages.append({"role": "assistant", "content": "new answer"})
        engine.ingest(_copy(messages))
        messages.append({"role": "user", "content": "next question"})
        engine.ingest(_copy(messages))

        assert _contents(engine)[seeded:] == ["new question", "new answer", "next question"]
    finally:
        _close(engine)


def _fail_save(engine: LCMEngine, tmp_path: Path, messages: list[dict]) -> None:
    engine._store.connection.execute("PRAGMA busy_timeout=0")
    other_writer = sqlite3.connect(tmp_path / "lcm.db", isolation_level=None)
    other_writer.execute("BEGIN IMMEDIATE")
    engine.ingest(_copy(messages))
    other_writer.close()
    assert engine.get_status()["consecutive_ingest_failures"] == 1


def _tool_round(stored: list[dict], *, text: str, result: str) -> list[dict]:
    """A new call that repeats the id and arguments of the first stored call."""
    call = next(m for m in _copy(stored) if m.get("tool_calls"))
    call["tool_calls"] = call["tool_calls"][:1]
    call.update(content=text, timestamp=1_796_000_001.0)
    return [
        call,
        {
            "role": "tool",
            "tool_call_id": call["tool_calls"][0]["id"],
            "content": result,
            "timestamp": 1_796_000_002.0,
        },
    ]


def test_reused_call_id_after_a_failed_save_repeats_no_stored_row(tmp_path):
    messages = _copy(_fixture()["stored"][:4])
    stored = _copy(messages)
    stored[0]["content"] += " "  # the resumed history does not line up
    seeded = _seed(tmp_path, stored)
    messages.append({"role": "user", "content": "new question", "timestamp": 1_796_000_000.0})

    engine = _replay_engine(tmp_path)
    try:
        _fail_save(engine, tmp_path, messages)
        engine.ingest(messages + _tool_round(stored, text="look again", result="another result"))

        assert _contents(engine)[seeded:] == ["new question", "look again", "another result"]
    finally:
        _close(engine)


def test_reused_call_id_after_a_failed_save_loses_no_new_row(tmp_path):
    stored = _copy(_fixture()["stored"][:11])
    result = next(m["content"] for m in stored if m["role"] == "tool")
    seeded = _seed(tmp_path, stored)
    # A compaction took the user messages and the first call out of the history.
    call, answer = _tool_round(stored, text="check again", result=result)
    messages = [_summary_scaffold()] + stored[5:] + [call]

    engine = _replay_engine(tmp_path)
    try:
        _fail_save(engine, tmp_path, messages)
        engine.ingest(_copy(messages) + [answer])

        assert _contents(engine)[seeded:] == ["check again", result]
    finally:
        _close(engine)


@pytest.mark.parametrize("change", ["stored by another engine", "sent again", "edited"])
def test_changed_history_after_a_failed_save_is_compared_again(tmp_path, change):
    data = _fixture()
    seeded = _seed(tmp_path, _stored_with_earlier_replay())
    messages = _copy(data["replay"]) + [{"role": "user", "content": "new question", "timestamp": 1_796_000_000.0}]

    engine = _replay_engine(tmp_path)
    try:
        _fail_save(engine, tmp_path, messages)
        if change == "stored by another engine":
            sibling = _replay_engine(tmp_path)
            sibling.ingest(_copy(messages))
            _close(sibling)
        elif change == "sent again":
            # Same text as a stored message. Only the timestamp shows that it is new.
            again = next(i for i, m in enumerate(messages) if m["content"] == "final question")
            messages[again]["timestamp"] = 1_796_000_001.0
        else:
            messages[-1]["content"] = "edited question"
        engine.ingest(_copy(messages))

        assert _contents(engine)[seeded:] == {
            "stored by another engine": ["new question"],
            "sent again": ["final question", "new question"],
            "edited": ["edited question"],
        }[change]
    finally:
        _close(engine)


def test_failed_session_end_save_does_not_repeat_rows_past_its_list(tmp_path):
    """The host can end a session with a list that stops before the last stored row."""
    data = _fixture()
    seeded = _seed(tmp_path, data["stored"])
    ended = [_summary_scaffold()] + _copy(data["stored"][5:12])
    ended.insert(-1, {"role": "user", "content": "notification", "timestamp": 1_795_000_000.5})

    engine = _replay_engine(tmp_path)
    try:
        engine._store.connection.execute("PRAGMA busy_timeout=0")
        other_writer = sqlite3.connect(tmp_path / "lcm.db", isolation_level=None)
        other_writer.execute("BEGIN IMMEDIATE")
        assert engine.on_session_end(SESSION_ID, _copy(ended)).reason == "sqlite_locked"
        other_writer.close()

        engine.ingest(ended + _copy(data["stored"][12:]) + [{"role": "user", "content": "next question"}])

        assert _contents(engine)[seeded:] == ["notification", "next question"]
    finally:
        _close(engine)
