"""All chats of one gateway read through one connection. A chat must only ever get its own rows."""
import sqlite3
import threading
import time
from contextlib import closing

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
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


def _keep_a_read_open(monkeypatch, store, read, save):
    """Run ``save`` after ``read`` has its first row and another connection has committed."""
    first_row, saved = threading.Event(), threading.Event()
    errors = []
    connect = sqlite3.connect

    def hold(raw):
        if threading.current_thread() is reader and not first_row.is_set():
            first_row.set()
            saved.wait(0.5)
        return raw.decode()

    def connect_and_hold(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.text_factory = hold
        return connection

    def run():
        try:
            read()
        except Exception as error:
            errors.append(error)

    reader = threading.Thread(target=run)
    store._conn.text_factory = hold
    monkeypatch.setattr(sqlite3, "connect", connect_and_hold)
    reader.start()
    try:
        assert first_row.wait(5)
        with closing(connect(store.db_path)) as other:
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
    ],
    ids=["identities", "metadata", "window", "evidence"],
)
def test_a_save_works_while_another_chat_reads(tmp_path, monkeypatch, read):
    store = MessageStore(tmp_path / "lcm.db")
    store.append_batch("chat", [{"role": "user", "content": str(index)} for index in range(4)], [5] * 4)
    store.write_metadata_json(["chat"], '"chat"')

    _keep_a_read_open(
        monkeypatch, store, lambda: read(store),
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
def test_a_chat_starts_while_another_chat_reads_its_state(tmp_path, monkeypatch, read):
    MessageStore(tmp_path / "lcm.db").close()
    state = LifecycleStateStore(tmp_path / "lcm.db")
    state.bind_session("session", conversation_id="chat")

    _keep_a_read_open(
        monkeypatch, state, lambda: read(state),
        lambda: state.bind_session("new session", conversation_id="new chat"),
    )

    assert state.get_by_session("new session").conversation_id == "new chat"
    state.close()


@pytest.mark.parametrize(
    "read",
    [
        lambda store: list(store.iter_session_message_identities("chat")),
        lambda store: store.scan_evidence_rows(),
    ],
    ids=["identities", "evidence"],
)
def test_a_session_ends_with_its_last_messages_while_another_chat_reads(tmp_path, monkeypatch, read):
    monkeypatch.setenv("LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS", "-1")
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path))
    engine._store.append_batch("chat", [{"role": "user", "content": str(index)} for index in range(4)], [5] * 4)
    engine.on_session_start("ending", platform="discord", conversation_id="ending-chat")

    _keep_a_read_open(
        monkeypatch, engine._store, lambda: read(engine._store),
        lambda: engine.on_session_end("ending", [{"role": "user", "content": "last"}]),
    )

    assert [row["content"] for row in engine._store.get_range("ending")] == ["last"]
    engine.shutdown()
