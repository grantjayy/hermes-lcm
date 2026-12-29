"""All chats of one gateway read through one connection. A chat must only ever get its own rows."""
import sqlite3
import threading
import time
from contextlib import closing

import pytest

from hermes_lcm.dag import SummaryDAG
from hermes_lcm.lifecycle_state import LifecycleStateStore
from hermes_lcm.store import MessageStore


def test_chats_that_read_at_the_same_time_get_their_own_rows(tmp_path):
    store = MessageStore(tmp_path / "lcm.db")
    chats = [f"chat-{number}" for number in range(4)]
    for chat in chats:
        store.append_batch(chat, [{"role": "user", "content": f"{chat} {index}"} for index in range(20)], [5] * 20)
        store.write_metadata_json([chat], f'"{chat}"')
    wrong = []
    start = threading.Barrier(len(chats))

    def read(chat):
        expected = [f"{chat} {index}" for index in range(20)]
        start.wait()
        end = time.monotonic() + 1
        while time.monotonic() < end and not wrong:
            try:
                rows = [row["content"] for row in store.iter_session_message_identities(chat)]
                value = store.read_metadata_json(chat)
            except Exception as error:
                wrong.append((chat, repr(error)))
                return
            if rows != expected or value != chat:
                wrong.append((chat, rows[:2], value))

    threads = [threading.Thread(target=read, args=(chat,)) for chat in chats]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    store.close()

    assert not wrong


def _keep_a_read_open(store, connection, read, save):
    """Run ``save`` after ``read`` has its first row and another connection has committed."""
    first_row, saved = threading.Event(), threading.Event()
    errors = []

    def hold(raw):
        if threading.current_thread() is reader and not first_row.is_set():
            first_row.set()
            saved.wait(0.5)
        return raw.decode()

    def run():
        try:
            read()
        except Exception as error:
            errors.append(error)

    reader = threading.Thread(target=run)
    connection.text_factory = hold
    reader.start()
    try:
        assert first_row.wait(5)
        with closing(sqlite3.connect(store.db_path)) as other:
            other.execute("INSERT INTO metadata(key, value) VALUES('other', '1')")
            other.commit()
        save()
    finally:
        saved.set()
        reader.join()
    assert not errors


@pytest.mark.parametrize(
    "read",
    [
        lambda store: list(store.iter_session_message_identities("chat")),
        lambda store: store.read_metadata_json("chat"),
        lambda store: store.load_session_window("chat", anchor_store_id=2),
        lambda store: store.scan_evidence_rows(),
        lambda store: store.scan_session_cleanup_stats(),
        lambda store: store.scan_session_retention_stats("chat"),
    ],
    ids=["identities", "metadata", "window", "evidence", "cleanup", "retention"],
)
def test_a_save_works_while_another_chat_reads(tmp_path, read):
    store = MessageStore(tmp_path / "lcm.db")
    SummaryDAG(tmp_path / "lcm.db").close()
    store.append_batch("chat", [{"role": "user", "content": str(index)} for index in range(4)], [5] * 4)
    store.write_metadata_json(["chat"], '"chat"')

    _keep_a_read_open(
        store, store._conn, lambda: read(store),
        lambda: store.append_batch("other chat", [{"role": "user", "content": "saved"}], [5]),
    )

    assert [row["content"] for row in store.get_range("other chat")] == ["saved"]
    store.close()


@pytest.mark.parametrize(
    "read",
    [
        lambda state: state.get_by_conversation("chat"),
        lambda state: state.get_by_session("session"),
    ],
    ids=["conversation", "session"],
)
def test_a_chat_starts_while_another_chat_reads_its_state(tmp_path, read):
    MessageStore(tmp_path / "lcm.db").close()
    state = LifecycleStateStore(tmp_path / "lcm.db")
    state.bind_session("session", conversation_id="chat")

    _keep_a_read_open(
        state, state._conn, lambda: read(state),
        lambda: state.bind_session("new session", conversation_id="new chat"),
    )

    assert state.get_by_session("new session").conversation_id == "new chat"
    state.close()
