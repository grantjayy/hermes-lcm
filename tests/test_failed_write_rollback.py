"""A write that loses a lock wait must leave its connection usable.

Python opens a transaction before the first INSERT, UPDATE or DELETE. If that
statement fails and nothing rolls back, the transaction stays open. The next
read on the connection then pins a snapshot, and after any other commit every
later write fails at once with SQLITE_BUSY_SNAPSHOT.

A rollback also ends any other transaction on that connection, so the operator
commands that share it must keep sibling writes out while they run.
"""

import sqlite3
import threading

import pytest

import hermes_lcm.command as command_mod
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


@pytest.fixture
def engine(tmp_path):
    config = LCMConfig(
        database_path=str(tmp_path / "engine.db"),
        ignore_session_patterns=["cron*"],
        doctor_clean_apply_enabled=True,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    engine._session_id = engine._conversation_id = "live"
    engine._lifecycle.bind_session("live")
    yield engine
    engine.shutdown()


class Sibling:
    """Run one action on another thread while a transaction is open."""

    def __init__(self, action):
        self._thread = threading.Thread(target=action)

    def start_and_give_it_a_chance(self):
        self._thread.start()
        self._thread.join(timeout=0.3)

    def finish(self):
        self._thread.join(timeout=10)
        assert not self._thread.is_alive()


def _failing_append(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.append("live", {"role": None, "content": "bad"})


SIBLING_WRITES = {
    "unchanged metadata": lambda store: store.write_metadata_json(["k"], "{}", skip_unchanged=True),
    "changed metadata": lambda store: store.write_metadata_json(["k"], "[]"),
    "failed append": _failing_append,
    "skipped tool-result rewrite": lambda store: store.gc_externalized_tool_result(999, "p"),
}


@pytest.mark.parametrize("name", SIBLING_WRITES)
def test_sibling_write_cannot_end_a_cleanup_transaction(engine, monkeypatch, name):
    store = engine._store
    store.write_metadata_json(["k"], "{}")
    message_id = store.append("cron-1", {"role": "user", "content": "stored"})
    engine._dag.add_node(SummaryNode(session_id="cron-1", summary="kept", source_ids=[message_id]))
    store.connection.execute(
        "CREATE TRIGGER fail_node_delete BEFORE DELETE ON summary_nodes "
        "BEGIN SELECT RAISE(ABORT, 'node delete failed'); END"
    )
    sibling = Sibling(lambda: SIBLING_WRITES[name](store))
    monkeypatch.setattr(
        engine,
        "_archive_chunks_for_messages",
        lambda *_args, **_kwargs: sibling.start_and_give_it_a_chance(),
    )

    result = handle_lcm_command("doctor clean apply", engine)
    sibling.finish()

    assert "cleanup apply rolled back" in result
    assert [row["content"] for row in store.get_range("cron-1")] == ["stored"]
    assert len(engine._dag.get_session_nodes("cron-1")) == 1


def test_sibling_write_cannot_end_an_index_repair_transaction(engine, monkeypatch):
    store = engine._store
    still_open = []

    def repair(conn, _spec):
        sibling = Sibling(lambda: store.write_metadata_json(["k"], "{}"))
        conn.execute("BEGIN IMMEDIATE")
        sibling.start_and_give_it_a_chance()
        still_open.append(conn.in_transaction)
        siblings.append(sibling)
        conn.rollback()
        return {"rebuilt": False, "triggers_recreated": False, "degraded": False}

    siblings = []
    monkeypatch.setattr(command_mod, "repair_external_content_fts", repair)
    monkeypatch.setattr(
        command_mod, "check_external_content_fts_integrity", lambda *_: {"status": "fail"}
    )

    result = handle_lcm_command("doctor repair apply", engine)
    for sibling in siblings:
        sibling.finish()

    assert "status: ok" in result
    assert still_open == [True, True]


def test_backup_does_not_save_half_of_a_failed_batch(engine):
    store = engine._store
    backup = Sibling(lambda: handle_lcm_command("backup", engine))

    def messages():
        yield {"role": "user", "content": "first of two"}
        backup.start_and_give_it_a_chance()
        raise RuntimeError("second message failed")

    with pytest.raises(RuntimeError, match="second message failed"):
        store._append_protected_batch("live", messages(), [0, 0])
    backup.finish()

    (backup_path,) = engine.backup_dir().glob("*.sqlite3")
    for path in (store.db_path, backup_path):
        with sqlite3.connect(path) as conn:
            assert conn.execute("SELECT COUNT(*) FROM messages").fetchone() == (0,)
        conn.close()
