"""The per-turn compaction limit of Hermes with a real LCM engine.

Hermes counts the compactions of one turn and stops at a limit. It resets the count when
a committed compaction reported progress and the next provider prompt is below the
threshold. ``_Host`` applies those gates without a Hermes installation or a model call.

Every host sends a compression boundary after it stored a compaction. An older host also
reads the progress flag of any engine and records the compaction. A newer one reads that
flag from its own compressor only, so LCM has to record the compaction at the boundary.
"""

import pytest

import hermes_lcm.engine as lcm_engine
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

THRESHOLD = 4_000
ROOMY = 3_600
MARGINAL = 3_601


class _Host:
    def __init__(self, engine, reads_engine_progress):
        self.engine = engine
        self.reads_engine_progress = reads_engine_progress
        self.attempts = 0
        self.messages = [{"role": "system", "content": "Complete the checks."}]

    def compact(self):
        self.attempts += 1
        for index in range(20):
            self.messages += [
                {"role": "user", "content": f"Check {len(self.messages)}/{index}. " + "detail " * 100},
                {"role": "assistant", "content": f"Result {len(self.messages)}/{index}. " + "result " * 100},
            ]
        self.messages = self.engine.compress(self.messages)
        self.commit()

    def commit(self):
        progress = self.reads_engine_progress and self.engine._last_compression_made_progress
        session = self.engine._session_id
        self.engine.on_session_start(
            session, boundary_reason="compression", old_session_id=session, platform="cli"
        )
        self.engine.last_prompt_tokens = -1
        if progress:
            self.record_boundary()

    def record_boundary(self):
        """Also the whole step of Hermes after a compaction that Codex ran by itself."""
        record = getattr(type(self.engine), "record_completed_compaction", None)
        if callable(record):
            record(self.engine, used_fallback=False)
        elif hasattr(self.engine, "_verify_compaction_cleared_threshold"):
            self.engine._verify_compaction_cleared_threshold = True

    def respond(self, prompt_tokens):
        pending = getattr(self.engine, "_verify_compaction_cleared_threshold", False)
        self.engine.update_from_response({"prompt_tokens": prompt_tokens} if prompt_tokens else {})
        if pending and 0 < prompt_tokens < self.engine.threshold_tokens:
            self.attempts = 0


@pytest.fixture(params=[True, False], ids=["older-host", "newer-host"])
def host(request, tmp_path, monkeypatch):
    engine = LCMEngine(
        config=LCMConfig(
            database_path=str(tmp_path / "budget.db"), fresh_tail_count=4, leaf_chunk_tokens=400
        )
    )
    engine.on_session_start("long-turn", platform="cli", context_length=200_000)
    engine.threshold_tokens = THRESHOLD
    monkeypatch.setattr(
        lcm_engine, "summarize_with_escalation", lambda **kwargs: ("Checks done. Continue.", 1)
    )
    yield _Host(engine, request.param)
    engine.shutdown()


def test_compactions_that_free_room_never_use_up_the_limit(host):
    for _ in range(12):
        host.compact()
        assert host.attempts == 1
        host.respond(ROOMY)
        assert host.attempts == 0


def test_compactions_that_leave_no_room_use_up_the_limit(host):
    host.compact()
    host.respond(MARGINAL)
    for expected in range(1, 11):
        host.compact()
        host.respond(MARGINAL)
        assert host.attempts == expected


def test_limit_resets_again_after_a_compaction_with_room(host):
    host.compact()
    host.respond(MARGINAL)
    host.compact()
    host.respond(ROOMY)
    assert host.attempts == 1
    host.compact()
    host.respond(ROOMY)
    assert host.attempts == 0


def test_compaction_with_room_resets_a_used_up_limit(host):
    """At the limit no later compaction comes that could give the credit."""
    host.compact()
    host.respond(MARGINAL)
    for _ in range(9):
        host.compact()
        host.respond(MARGINAL)
    host.compact()
    assert host.attempts == 10
    host.respond(ROOMY)
    assert host.attempts == 10
    host.respond(ROOMY + 100)
    assert host.attempts == 0


def test_failed_compaction_gets_no_credit_for_a_small_prompt(host, monkeypatch):
    host.compact()
    host.respond(MARGINAL)

    def fail(*args, **kwargs):
        raise RuntimeError("summary failed")

    monkeypatch.setattr(host.engine, "_compress_impl", fail)
    with pytest.raises(RuntimeError, match="summary failed"):
        host.compact()
    host.commit()
    host.respond(ROOMY)
    host.respond(ROOMY)
    assert host.attempts == 1


@pytest.mark.parametrize("first_prompt", [0, THRESHOLD, THRESHOLD + 2_000])
def test_only_the_first_response_after_a_compaction_can_reset_the_limit(host, first_prompt):
    host.compact()
    host.respond(first_prompt)
    host.respond(100)
    assert host.attempts == 1


def test_growth_after_a_compaction_with_room_is_not_a_compaction_without_room(host):
    host.compact()
    host.respond(ROOMY)
    host.respond(MARGINAL)
    host.respond(THRESHOLD + 1)
    host.compact()
    host.respond(ROOMY)
    assert host.attempts == 0


def test_compaction_that_the_host_refused_to_store_does_not_reset_the_limit(host):
    host.compact()
    host.respond(ROOMY)
    host.attempts += 1
    filler = [{"role": "user", "content": "detail " * 200}, {"role": "assistant", "content": "ok " * 200}]
    host.engine.compress(host.messages + filler * 10)
    assert host.engine._last_compression_made_progress
    host.respond(ROOMY)
    assert host.attempts == 1


def test_failed_compaction_does_not_reset_the_limit(host, monkeypatch):
    host.compact()
    host.respond(ROOMY)

    def fail(*args, **kwargs):
        raise RuntimeError("summary failed")

    monkeypatch.setattr(host.engine, "_compress_impl", fail)
    with pytest.raises(RuntimeError, match="summary failed"):
        host.compact()
    host.commit()
    host.respond(ROOMY)
    assert host.attempts == 1


def test_auxiliary_usage_does_not_settle_the_main_compaction(host, monkeypatch):
    host.compact()
    with monkeypatch.context() as patch:
        patch.setattr(host.engine, "_thread_context_stateless", lambda: True)
        patch.setattr(host.engine, "_thread_context_session_id", lambda: "")
        host.engine.update_from_response({"prompt_tokens": MARGINAL})
    host.respond(ROOMY)
    assert host.attempts == 0


def test_auxiliary_compaction_leaves_no_open_reset(host, monkeypatch):
    monkeypatch.setattr(host.engine, "_thread_context_stateless", lambda: True)
    monkeypatch.setattr(host.engine, "_thread_context_session_id", lambda: "")
    host.compact()
    host.respond(ROOMY)
    host.respond(ROOMY)
    assert host.attempts == 1


def test_subagent_cannot_use_the_credit_of_the_main_compaction(host, monkeypatch):
    """The credit stays open while the main chat runs its tools, and a subagent is one."""
    host.compact()
    host.respond(MARGINAL)
    host.compact()
    host.respond(ROOMY)
    subagent = _Host(host.engine, host.reads_engine_progress)
    with monkeypatch.context() as patch:
        patch.setattr(host.engine, "_thread_context_stateless", lambda: True)
        patch.setattr(host.engine, "_thread_context_session_id", lambda: "")
        for expected in range(1, 11):
            subagent.compact()
            subagent.respond(MARGINAL)
            assert subagent.attempts == expected


def test_native_codex_compaction_in_a_subagent_leaves_no_open_reset(host, monkeypatch):
    monkeypatch.setattr(host.engine, "_thread_context_stateless", lambda: True)
    monkeypatch.setattr(host.engine, "_thread_context_session_id", lambda: "")
    host.record_boundary()
    for expected in range(1, 11):
        host.compact()
        host.respond(MARGINAL)
        assert host.attempts == expected


def test_session_reset_drops_a_pending_reset(host):
    host.compact()
    host.engine.on_session_reset()
    host.respond(ROOMY)
    assert host.attempts == 1
