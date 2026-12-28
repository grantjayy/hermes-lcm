"""All chats of one gateway read through one connection. A chat must only ever get its own rows."""
import threading
import time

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
