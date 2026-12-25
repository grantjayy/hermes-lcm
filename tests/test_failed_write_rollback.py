"""A write that loses a lock wait must leave its connection usable.

Python opens a transaction before the first INSERT, UPDATE or DELETE. If that
statement fails and nothing rolls back, the transaction stays open. The next
read on the connection then pins a snapshot, and after any other commit every
later write fails at once with SQLITE_BUSY_SNAPSHOT.

`/lcm doctor` maintenance runs its own transaction on the same connection, so a
write may only roll back a transaction that it opened.
"""

import itertools
import sqlite3
from types import SimpleNamespace

import pytest

from hermes_lcm.command import _delete_clean_candidates_atomically, _ensure_inflight_table
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryDAG, SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.store import MessageStore
from hermes_lcm.vector_store import EmbeddingIdentity, VectorStore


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


class _RollbackBefore:
    """The shared connection, with a sibling rollback before chosen statements.

    A rollback releases the write lock, so ``after`` can write from elsewhere.
    """

    def __init__(self, conn, points, after):
        self._conn = conn
        self._points = points
        self._after = after
        self.statements = 0

    def _interrupt(self):
        if self.statements in self._points:
            self._conn.rollback()
            self._after()
        self.statements += 1

    def execute(self, *args):
        self._interrupt()
        return self._conn.execute(*args)

    def executemany(self, *args):
        self._interrupt()
        return self._conn.executemany(*args)

    def commit(self):
        self._interrupt()
        self._conn.commit()

    def rollback(self):
        self._conn.rollback()


@pytest.mark.parametrize("switch_session", [False, True], ids=["rollback", "rollback and /new"])
def test_sibling_rollbacks_never_widen_a_cleanup(tmp_path, switch_session):
    engine = LCMEngine(
        config=LCMConfig(database_path=str(tmp_path / "lcm.db"), embeddings_enabled=True),
        hermes_home=str(tmp_path / "home"),
    )
    store = engine._store
    conn = store.connection
    other = sqlite3.connect(tmp_path / "lcm.db", isolation_level=None)
    vectors = VectorStore(tmp_path / "lcm.db")
    vectors.register_profile("m", "ollama", 3)
    summary_identity = vectors.capture_identity("m")
    vectors.register_profile("m", "ollama", 3, task="chunk")
    chunk_identity = EmbeddingIdentity.canonical("ollama", "m", "", 3, "float32", "little", "chunk")
    _ensure_inflight_table(vectors.connection)

    def rows(session_id):
        node = "summary_nodes JOIN {} ON embedded_id = CAST(node_id AS TEXT)"
        return [
            conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {column} = ?", (session_id,)).fetchone()[0]
            for table, column in (
                ("messages", "session_id"),
                ("messages JOIN lcm_chunk_meta USING (store_id)", "archived = 0 AND messages.session_id"),
                ("summary_nodes", "session_id"),
                (node.format("lcm_embedding_vectors"), "summary_nodes.session_id"),
                (node.format("lcm_embedding_meta"), "summary_nodes.session_id"),
                (node.format("lcm_embedding_backfill_inflight"), "summary_nodes.session_id"),
                ("lcm_lifecycle_state", "current_session_id"),
            )
        ]

    def clean(active, junk, points=()):
        for session_id in (active, junk):
            message_id = store.append(session_id, {"role": "user", "content": "stored"})
            node_id = engine._dag.add_node(
                SummaryNode(session_id=session_id, summary="s", source_ids=[message_id])
            )
            engine._lifecycle.bind_session(session_id)
            vectors.record_embedding(
                node_id, "summary", "m", [1.0, 0.0, 0.0], identity=summary_identity
            )
            vectors.record_chunk_embedding(
                f"{message_id}:0", "m", [1.0, 0.0, 0.0], store_id=message_id, chunk_index=0,
                char_start=0, char_end=6, token_estimate=1, identity=chunk_identity,
            )
            other.execute(
                "INSERT INTO lcm_embedding_backfill_inflight(embedded_id, identity_hash, state) "
                "VALUES (?, 'identity', 'uncertain')",
                (str(node_id),),
            )
        expected = {active: rows(active)}

        def move_junk_to_a_new_session():
            # What /new does: the rows stay, but another session owns them now.
            if not switch_session or "fresh" in expected:
                return
            other.execute("UPDATE messages SET session_id = 'fresh' WHERE session_id = ?", (junk,))
            other.execute("UPDATE summary_nodes SET session_id = 'fresh' WHERE session_id = ?", (junk,))
            other.execute(
                "UPDATE lcm_lifecycle_state SET current_session_id = 'fresh' "
                "WHERE current_session_id = ?",
                (junk,),
            )
            expected["fresh"] = rows("fresh")

        shared = _RollbackBefore(conn, points, move_junk_to_a_new_session)
        cleanup = SimpleNamespace(
            _store=SimpleNamespace(connection=shared),
            _session_id=active,
            _archive_chunks_for_messages=engine._archive_chunks_for_messages,
            _purge_embeddings_for_nodes=engine._purge_embeddings_for_nodes,
        )
        try:
            _delete_clean_candidates_atomically(cleanup, {junk})
        except sqlite3.OperationalError as exc:
            assert "no such table" in str(exc)
        assert {session_id: rows(session_id) for session_id in expected} == expected, points
        return shared.statements

    try:
        # Each run cleans the session that is active in the next one.
        statements = clean("a", "b")
        assert min(rows("a")) == 1 and max(rows("b")) == 0
        assert conn.execute("SELECT COUNT(*) FROM lcm_embedding_vectors").fetchone() == (1,)
        points = range(statements)
        cases = [(p,) for p in points] + list(itertools.combinations(points, 2))
        for number, case in enumerate(cases):
            active, junk = ("b", "a") if number % 2 == 0 else ("a", "b")
            clean(active, junk)
            # An earlier cleanup that failed can leave its list committed.
            SummaryDAG.stage_delete_session_scope(conn, [junk])
            conn.commit()
            clean(junk, active, case)
            other.execute("DELETE FROM lcm_lifecycle_state")
    finally:
        vectors.close()
        other.close()
        engine.shutdown()
