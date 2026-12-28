"""A user message that Hermes has joined onto the summaries is not lost at the next compaction.

The summaries that LCM puts first have the role ``user``. When the first raw message after them
has it too, Hermes joins the two before its next request.
"""
import re

import pytest

import hermes_lcm.engine as engine_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens

SESSION = "joined"


@pytest.fixture
def requests(monkeypatch):
    """Replace the model call and record the text of each leaf request."""
    texts = []

    def summarize(**kwargs):
        if kwargs["depth"] == 0:
            texts.append(kwargs["text"])
        return f"SUMMARY-{len(texts)}\nExpand for details about: part {len(texts)}", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    return texts


@pytest.fixture
def new_engine(tmp_path, requests):
    engines = []

    def build(**config):
        engine = LCMEngine(config=LCMConfig(
            fresh_tail_count=4, leaf_chunk_tokens=400, database_path=str(tmp_path / "lcm.db"), **config,
        ))
        engine.on_session_start(SESSION, platform="cli", context_length=200_000)
        engine.threshold_tokens = 1500
        engines.append(engine)
        return engine

    yield build
    for engine in engines:
        engine.shutdown()


def talk(start, count, first="user"):
    roles = ("user", "assistant") if first == "user" else ("assistant", "user")
    return [
        {
            "role": roles[index % 2],
            "content": f"MSG-{start + index:03} " + "word " * 90,
            "message_uid": f"uid-{start + index:03}",
        }
        for index in range(count)
    ]


def compress(engine, messages):
    return engine.compress(list(messages), current_tokens=count_messages_tokens(messages))


def as_hermes_sends_it(messages):
    """Join user messages in a row, as Hermes does before a request."""
    joined = []
    for message in messages:
        if joined and joined[-1]["role"] == message["role"] == "user":
            joined[-1] = {
                "role": "user",
                "content": joined[-1]["content"] + "\n\n" + message["content"],
                "_absorbed_message_uids": [message["message_uid"]],
            }
        else:
            joined.append(dict(message))
    return joined


def names(text):
    return re.findall(r"MSG-\d{3}", text)


def summarized(engine):
    """The stored messages that the leaves link to, once for each link."""
    return sorted(
        name
        for leaf in engine._dag.get_session_nodes(SESSION, depth=0)
        for store_id in leaf.source_ids
        for name in names(engine._store.get(store_id)["content"])
    )


@pytest.mark.parametrize("sweep, count, joined", [
    (True, 20, "MSG-016"),  # the first message of the fresh tail
    (False, 17, "MSG-006"),  # the first message after a leaf chunk, far from the tail
], ids=["fresh-tail", "leaf-chunk"])
def test_the_joined_message_gets_into_the_next_summary(new_engine, requests, sweep, count, joined):
    engine = new_engine(threshold_full_sweep_enabled=sweep, dynamic_leaf_chunk_enabled=not sweep)
    chat = as_hermes_sends_it(compress(engine, talk(0, count)))
    assert "SUMMARY-1" in chat[0]["content"] and names(chat[0]["content"]) == [joined]

    first = "assistant" if chat[-1]["role"] == "user" else "user"
    result = compress(engine, chat + talk(count, 12, first))

    assert names("".join(requests)).count(joined) == 1
    assert "SUMMARY" not in "".join(requests)
    shown = names("".join(message["content"] for message in result))
    assert sorted(summarized(engine) + shown) == [f"MSG-{index:03}" for index in range(count + 12)]


def test_the_joined_message_stays_when_there_is_too_little_to_compact(new_engine, requests):
    engine = new_engine(threshold_full_sweep_enabled=True)
    chat = as_hermes_sends_it(compress(engine, talk(0, 20)))
    engine._config.threshold_full_sweep_enabled = False
    engine._config.leaf_chunk_tokens = 10_000
    written = len(requests)

    result = compress(engine, chat + talk(20, 2))

    assert len(requests) == written
    assert names("".join(message["content"] for message in result)) == [f"MSG-{index:03}" for index in range(16, 22)]
    assert [message["message_uid"] for message in result[1:]] == [f"uid-{index:03}" for index in range(16, 22)]


def test_a_joined_message_that_quotes_a_summary_is_kept_whole(new_engine, requests):
    engine = new_engine(threshold_full_sweep_enabled=True)
    messages = talk(0, 20)
    quote = "MSG-016 what does this mean?\n[Recent Summary (d0, node 1)]\nit ends so\n[Expand for details: x]\n\nMSG-END"
    messages[16]["content"] = quote
    chat = as_hermes_sends_it(compress(engine, messages))
    assert chat[0]["content"].endswith("\n\n" + quote)

    compress(engine, chat + talk(20, 12))

    assert sum(quote in text for text in requests) == 1
