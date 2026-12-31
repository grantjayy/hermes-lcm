"""A reply that the host decides to show after the turn is still shown after a compaction.

Hermes stores the reply of a turn that a background result started as hidden, because the turn may end in silence.
It ingests the turn at that point, and settles afterwards whether the reply shows.
"""

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

REPLY = "The job is done."


@pytest.fixture
def engine(tmp_path):
    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "lcm.db")), hermes_home=str(tmp_path / "home"))
    engine.on_session_start("settled", platform="local", conversation_id="settled", context_length=200_000)
    yield engine
    engine._store.close()
    engine._dag.close()
    engine._lifecycle.close()


def _turn():
    return [
        {"role": "user", "content": "[background result]", "display_kind": "process_complete", "timestamp": 1.0},
        {"role": "assistant", "content": REPLY, "timestamp": 2.0, "display_kind": "hidden",
         "display_metadata": {"pending_silence_turn": "turn-1"}},
    ]


def _settle(messages, silent):
    """gateway/reply_delivery.py ``settle_local_reply``: the metadata changes in place, the kind on the row alone."""
    reply = messages[-1]
    reply["display_metadata"]["settled_silence_turn"] = reply["display_metadata"].pop("pending_silence_turn")
    if not silent:
        del reply["display_kind"]


@pytest.mark.parametrize("next_message", [[], [{"role": "user", "content": "And now?", "timestamp": 3.0}]])
@pytest.mark.parametrize("silent", [False, True])
def test_a_settled_reply_keeps_how_the_host_shows_it(engine, silent, next_message):
    messages = _turn()
    engine._ingest_messages(messages)
    _settle(messages, silent)

    replayed = engine._ingest_messages([dict(message) for message in messages] + next_message)

    assert [message["content"] for message in replayed] == [message["content"] for message in messages + next_message]
    assert replayed[0]["display_kind"] == "process_complete"
    assert replayed[1].get("display_kind") == ("hidden" if silent else None)
    assert replayed[1]["display_metadata"] == {"settled_silence_turn": "turn-1"}
