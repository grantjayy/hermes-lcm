"""A write that loses a lock wait must leave its connection usable.

Python opens a transaction before the first INSERT, UPDATE or DELETE. If that
statement fails and nothing rolls back, the transaction stays open. The next
read on the connection then pins a snapshot, and after any other commit every
later write fails at once with SQLITE_BUSY_SNAPSHOT.

`/lcm doctor` maintenance runs its own transaction on the same connection, so a
write may only roll back a transaction that it opened.
"""

import sqlite3

import pytest

from hermes_lcm.command import handle_lcm_command
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.store import MessageStore


def _node(summary="summary"):
    return SummaryNode(session_id="s", summary=summary, source_ids=[1])


WRITES = {
    "add_node": ("dag", lambda dag: dag.add_node(_node())),
    "reassign_session_nodes": ("dag", lambda dag: dag.reassign_session_nodes("s", "t")),
    "append": ("store", lambda store: store.append("s", {"role": "user", "content": "new"})),
    "append_batch": (
        "store",
        lambda store: store.append_batch("s", [{"role": "user", "content": "new"}]),
    ),
    "reassign_session_messages": (
        "store",
        lambda store: store.reassign_session_messages("s", "t"),
    ),
    "delete_session_messages": ("store", lambda store: store.delete_session_messages("s")),
    "gc_externalized_tool_result": (
        "store",
        lambda store: store.gc_externalized_tool_result(1, "placeholder"),
    ),
    "pin": ("store", lambda store: store.pin(1)),
    "unpin": ("store", lambda store: store.unpin(1)),
    "write_metadata_json": ("store", lambda store: store.write_metadata_json(["k"], "{}")),
}


@pytest.fixture
def lcm(tmp_path):
    path = tmp_path / "lcm.db"
    helpers = {"store": MessageStore(path), "dag": SummaryDAG(path)}
    helpers["store"].append("s", {"role": "tool", "content": "old", "tool_call_id": "c"})
    helpers["dag"].add_node(_node("old"))
    for helper in helpers.values():
        # Fail a contended write now instead of after the 30 second wait.
        helper.connection.execute("PRAGMA busy_timeout=0")
    other = sqlite3.connect(path, isolation_level=None)
    yield helpers, other
    other.close()
    for helper in helpers.values():
        helper.close()


@pytest.mark.parametrize("name", WRITES)
def test_write_works_again_after_a_lost_lock_wait(lcm, name):
    helpers, other = lcm
    kind, write = WRITES[name]
    helper = helpers[kind]

    other.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError, match="database is locked"):
        write(helper)
    other.execute("COMMIT")

    # A normal read, then a commit from another connection.
    helper.connection.execute("SELECT COUNT(*) FROM messages").fetchall()
    other.execute("INSERT INTO metadata(key, value) VALUES('other', '1')")

    write(helper)

    # The retry is committed: the other connection can write straight away.
    other.execute("UPDATE metadata SET value = '2' WHERE key = 'other'")


def test_failed_archive_step_undoes_the_tool_result_rewrite(lcm):
    helpers, _other = lcm
    store = helpers["store"]

    def fail(_conn, _store_id):
        raise RuntimeError("archive failed")

    with pytest.raises(RuntimeError, match="archive failed"):
        store.gc_externalized_tool_result(1, "placeholder", before_commit=fail)
    store.append("s", {"role": "user", "content": "next"})

    assert store.get(1)["content"] == "old"


def _failing_append(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.append("s", {"role": None, "content": "bad"})


@pytest.mark.parametrize(
    "write",
    [
        _failing_append,
        lambda store: store.write_metadata_json(["k"], "{}", skip_unchanged=True),
        lambda store: store.gc_externalized_tool_result(999, "placeholder"),
    ],
    ids=["failed write", "unchanged metadata", "skipped tool-result rewrite"],
)
def test_write_leaves_a_maintenance_transaction_to_its_owner(lcm, write):
    helpers, _other = lcm
    store = helpers["store"]
    store.write_metadata_json(["k"], "{}")
    store.connection.execute("BEGIN IMMEDIATE")
    store.connection.execute("DELETE FROM messages")

    write(store)

    assert store.connection.execute("SELECT COUNT(*) FROM messages").fetchone() == (0,)
    store.connection.rollback()
    assert store.get(1)["content"] == "old"


@pytest.mark.parametrize("first_cleanup", ["succeeds", "fails after its list was committed"])
def test_rollback_during_cleanup_does_not_delete_the_previous_cleanup_list(
    tmp_path, monkeypatch, first_cleanup
):
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        ignore_session_patterns=["cron*"],
        doctor_clean_apply_enabled=True,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    store = engine._store

    def seed(session_id):
        message_id = store.append(session_id, {"role": "user", "content": "stored"})
        engine._dag.add_node(
            SummaryNode(session_id=session_id, summary="kept", source_ids=[message_id])
        )

    def failing_batch(*_args, **_kwargs):
        with pytest.raises(sqlite3.IntegrityError):
            store._append_protected_batch("live", [{"role": None, "content": "bad"}])

    try:
        engine._session_id = "live"
        seed("cron-old")
        if first_cleanup == "succeeds":
            assert "status: ok" in handle_lcm_command("doctor clean apply", engine)
        else:
            SummaryDAG.stage_delete_session_scope(store.connection, ["cron-old"])
            store.connection.commit()
        # The cleaned session is active again, so cleanup must not touch it.
        engine._session_id = "cron-old"
        seed("cron-old")
        seed("cron-new")
        messages = len(store.get_range("cron-old"))
        summaries = len(engine._dag.get_session_nodes("cron-old"))
        monkeypatch.setattr(engine, "_archive_chunks_for_messages", failing_batch)

        handle_lcm_command("doctor clean apply", engine)

        assert len(store.get_range("cron-old")) == messages
        assert len(engine._dag.get_session_nodes("cron-old")) == summaries
    finally:
        engine.shutdown()
