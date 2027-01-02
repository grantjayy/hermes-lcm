# Changelog

This repo also publishes GitHub Releases. This file is the repo-root release surface for operators who want the recent release arc without leaving the checkout.

## Unreleased

### Added

- LCM tool calls that take 3 seconds or more log two INFO records:
  `LCM slow tool call running` (the calling thread's stack and other plugin
  threads at the 3-second mark) and `LCM slow tool call done` (total, ingest
  and handler time). Neither holds tool arguments or message text.
- `lcm.threshold_full_sweep_enabled` in `config.yaml` turns on the threshold full
  sweep for one profile. LCM now reads its `config.yaml` settings from the profile
  that loads it, also when one gateway process serves several profiles.
- `lcm.kept_user_messages_max_tokens` in `config.yaml`, or
  `LCM_KEPT_USER_MESSAGES_MAX_TOKENS`, keeps what people wrote word for word above the
  summaries through every compaction. Before, LCM kept one message for one compaction,
  and that was often a background result that the host had sent with the role `user`.
  A one-shot session keeps the order that started it. It is off by default.
- `lcm.prepare_ahead_enabled` in `config.yaml`, or `LCM_PREPARE_AHEAD_ENABLED`, writes
  the summaries of the next threshold full sweep while the chat still works. The
  compaction still stores them in order, and it takes an early answer only for exactly
  the same request. It is off by default and can be switched while the host runs. It
  stays off with large-output externalization or ignored message patterns.
- `lcm.prepare_ahead_one_shot_enabled` in `config.yaml`, or
  `LCM_PREPARE_AHEAD_ONE_SHOT_ENABLED`, also writes the summaries ahead in one-shot
  sessions. There, only what a person wrote is then the focus of a summary, because a
  notice about each finished job would make the early summaries worthless. It is off by
  default and needs `lcm.prepare_ahead_enabled`.

### Changed

- The summary prompt says that coverage matters more than brevity. Models tended to
  stop far below the token limit and leave out decisions and open problems. On 28
  production inputs, scored blind against an answer key, this gained 2 to 5 points of 100.
- A threshold full sweep has 300 seconds instead of 120, and always uses the
  largest leaf chunk. At 120 seconds it stopped after a few chunks and left most
  of a long history raw.

### Fixed

- Loading a chat again does not store it a second time when its first message says the same as
  the last stored one. That is common in a chat that mostly answers "nothing to report". LCM
  took that one message for the end of the stored chat and everything after it for new. Now it
  checks the rest of the list against the store too.
- Summaries keep the links to their messages after a compaction that the host could not save.
  LCM had already moved its position past messages that were still in the chat. The next
  compactions then linked later messages with the same words, or none, and moved the position
  further ahead. A compaction now starts at the first message that is still in the chat.
- A message that quotes a summary is stored when a chat is loaded again. LCM took its text for
  one of its own summaries, wherever it stood. Now only what stands in front of the chat counts
  as one.
- A compaction that frees room resets the host's per-turn limit (`compression.max_attempts`) by
  itself, one response later. Until now it got that credit only through the next compaction. So
  when weak compactions had used up the limit, a good last one did not help: the host allowed no
  further one, and the turn grew until the provider refused the prompt. Compactions that leave
  less than 10% of the threshold free still count.
- Opening a store takes the same time however many messages it holds. Each start counted every
  message and every row of the search index, twice. With a few million messages on a busy disk,
  that could outlast the time that Hermes gives a plugin to load, and the session then ran on
  the built-in compressor. A start now compares the first and the last row of both, and counts
  only when they differ or a trigger of the index is missing.
- A scheduled job uses the `LCM_*` settings of its profile. Hermes loads the plugins of such a
  job before it reads the profile's `.env`, so LCM kept its defaults for the whole job. It also
  started the full search index check where `LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS=-1` turns it
  off, and other chats could not save their messages while that check ran. LCM now takes the
  settings that the environment lacks from that file while it loads.
- A long turn keeps compacting on newer Hermes versions too. Hermes now reads the result of a
  compaction from its own compressor only, so every LCM compaction again counted toward
  `compression.max_attempts`. LCM now records the result itself when Hermes reports that it
  stored the compaction. Compactions that barely help stay limited.
- A reply that the chat has already shown stays visible after a compaction. The host stores the
  reply of a turn that a background result started as hidden, and decides after the turn whether
  it shows. LCM had copied the message before that decision and handed the old copy to the next
  compaction, which stored the reply as hidden again.
- A summary links all the messages that it was written from, also when the host saved one
  of them with a shorter text than it sent. The host adds a note for the model to a notice
  about a background result and saves the notice without it. After a compaction LCM took the
  saved text for a new message, stored a second copy at the end, and linked that one. The
  messages between the two rows then got no link, and `lcm_expand` did not show them. LCM
  now treats both texts as one message. A summary without any stored message also no longer
  sets the compaction frontier back to the start of the session.
- An early summary stays in memory until its chat has used it. All chats of a profile shared
  the newest 64 answers, and used ones kept their place. So busy chats pushed out what a
  quieter one still needed, mostly its summaries of summaries, which are written one
  compaction ahead. That chat then wrote them again while it waited, for several minutes.
- A picture counts as many tokens as the host has learned that the provider charges for it, or
  1,500. LCM counted the base64 data of a picture as text, so ten screenshots counted as
  several hundred thousand tokens and the chat was compacted far below its threshold. Documents,
  audio and video still count by their size. A finished summary is still found again after that
  price has changed.
- A background compaction gets its early summaries also when a new message starts a turn
  beside it. The message changes the focus of the summaries. The turn then stopped the calls
  that the compaction was waiting for and asked for others, so the compaction wrote its
  summaries one by one. The turn now asks for nothing while the compaction waits.
- A save no longer fails while another chat of the same gateway compares its history with
  the stored messages. SQLite refuses a save at once with `database is locked`
  (`SQLITE_BUSY_SNAPSHOT`) when a read is open on the same connection and another
  connection has committed since it began. The messages were then stored late, sometimes
  together with a second copy of old ones. This comparison, which runs at the start of a
  turn or a compaction, and two reads of the evidence tools now have a connection of
  their own.
- Early summaries no longer open telemetry scopes inside the running turn. They run beside
  it, so these scopes could not close in order, and a long turn ended with the warning
  `scope handle is not at the top of the stack`. Hermes telemetry now leaves these calls out.
- Chats of one gateway no longer read each other's rows. They share one SQLite connection, and
  from Python 3.12 on its statement cache could hand one statement to two chats that ran the
  same query at the same moment. One of them then got rows of the other chat, only some of its
  own rows, or an error such as `SQLITE_MISUSE`. A chat that was loaded again after such a read
  could store old messages a second time. The shared connections now run without that cache.
- A user message right behind the summaries gets into the next summary. Hermes joins two
  user messages in a row, and the summaries have the role `user`. LCM took the joined
  text for old summaries and dropped all of it, so the message was in no summary. The
  message store kept it.
- A compaction again makes progress when the chat already shows the summary of its
  oldest messages. Hermes can put the previous reply back after a compaction. LCM then
  reused the summary of that reply and stopped, Hermes put the reply back again, and
  the turn lost one of its compaction attempts for nothing. Such messages are now
  summarized again, as before the reuse of summaries.
- A summary call that starts near the end of a threshold full sweep keeps its normal
  timeout. LCM cut the timeout to the rest of the 300 seconds, so a call could get
  less than a second. It then failed on every route, the host held healthy providers
  as down, and the open summary circuit left the next compactions incomplete.
- A summary of summaries is written from their whole text again. JSON escaping adds
  about 1% to ordinary text, and LCM took that as over budget: it cut the same amount
  out of the middle of the source, often through the first lines of a summary.
  Only text that escaping makes more than 5% larger is still shortened.
- A start no longer clears the flag of a damaged search index without a check. It
  cleared the flag after it had started the background check, so a quick check lost
  its own result. Now only a check that passes or a rebuild clears the flag.
- A compaction no longer summarizes messages again that a published leaf already
  covers. Hermes can compact a nearly full chat in the background while a turn
  runs. The turn still held the raw messages, compacted them a second time, and
  the chat then showed both summaries. The turn now reuses the existing leaves,
  and makes no model call when they already bring it below the threshold.
- One lost lock wait no longer blocks every later summary of a process. A write
  that failed with `database is locked` left its transaction open on the shared
  connection. After the next read and any commit from another connection, each
  later write failed at once, also when no other writer was active, and each
  failed compaction ended its turn. The message store and the summary DAG now
  roll back a failed write.
- `/lcm doctor clean apply` no longer deletes summaries of a session from an
  earlier cleanup when a save fails while it runs. The rollback of that save
  brought back the earlier list of sessions.
- Startup no longer mistakes a message that another process saves at that moment
  for a damaged search index. LCM counted the messages and the indexed documents
  in two statements, so a row committed in between made the counts differ. It
  then ran the full index check while it held the write lock, even with
  `LCM_FTS_INTEGRITY_CHECK_INTERVAL_HOURS=-1`. On a large database this blocked
  every other process for minutes, and their saves failed with `database is
  locked`. Both counts now come from one statement, and startup no longer runs a
  check that the interval skips.
- A long turn no longer stops compacting after `compression.max_attempts`
  compactions. Hermes resets that count after a compaction that worked, but LCM
  never reported one, so every compaction of the turn counted. The context then
  grew until the provider refused the request. LCM now reports the result. When the
  first prompt after a compaction leaves less than 10% of the threshold free, the
  next compaction still counts, so compactions that barely help stay limited.
  Subagents keep the old count. Based on an upstream pull request by Elevatormusic.
- Binding a session no longer scans the whole message store. Once the lifecycle
  table passed `empty_lifecycle_gc_threshold` rows, every bind read every entry of
  a message index while it held the write lock. On a large database this blocked
  the host's event loop for tens of seconds. The cleanup now looks up only the
  sessions in the lifecycle table, and takes the write lock only when it has rows
  to delete. When another writer is active, it leaves the rows for a later bind.
- Compaction no longer drops a tool result from the active context. A leaf chunk
  could end between a tool call and its result. The result then had no call, so
  LCM removed it before any summary had seen it. This also happened without the
  full sweep.
- A threshold full sweep no longer replaces history with a raw cut when a later
  summary fails. It now stops and keeps those messages.
- A subagent now gets its own context window and compaction threshold. LCM
  dropped the host's `update_model` call on a subagent's own new engine, so the
  threshold stayed 0. The subagent never compacted before the provider refused
  the request. After the recovery compaction, the host still read the smaller
  request as over the threshold and stopped the subagent. Taken from upstream
  pull request 685 by trevornk.
- Compacting a subagent keeps its task. LCM now pins the first message in the
  Hermes compressor it uses for a subagent, as Hermes does without LCM. It also
  no longer cuts a subagent's messages to reach the threshold.
- LCM no longer stores a conversation again after a compaction or after a
  new agent binds to a stored session. When LCM cannot find its place in the
  incoming list, it compares the list with the stored rows of the session and
  stores what the store does not show it holds. Text alone does not establish
  that a message is a copy. A row is stored again when nothing in the store
  shows that it is a copy, for example the last answer of a list without a
  host timestamp, or a turn on a host that puts no timestamp on user messages.
  The position search after a restart computes the replay identity of each
  message once. Known limit: a user message with the host timestamp and the
  text of a stored user message counts as a copy. A platform that delivers an
  edited message with the timestamp of its first send can therefore lose the
  edit in the LCM store, when the text did not change and the first send is no
  longer in the conversation list. The session record of the host keeps the
  message. Built on three upstream pull requests: 629 by Kyzcreig (test
  harness by bogagyn), 695 by subimpact, and 556 by Milgauss.
- Broad newest-first message searches no longer time out on large stores.
  `MessageStore.search` now picks the result row ids first and computes rank,
  snippet and columns only for those rows; results are unchanged.
- Hide `lcm_retrieve` and `lcm_query_state` from both tool exposure paths when adaptive retrieval or assertions, respectively, are disabled.
- Build the synthetic PEM redaction fixture at runtime so Hermes plugin security scanning no longer reports an embedded private key.
- Declare the three registered hooks in plugin.yaml while retaining the 15 public context-engine tool schemas in the manifest.
- SQLite artifact hardening no longer drops the locks of live SQLite
  connections. On POSIX, closing any descriptor for a file releases every
  advisory lock the process holds on it, which let a sibling process checkpoint
  and unlink a WAL generation that was still in use (see
  <https://www.sqlite.org/howtocorrupt.html>, section 2.2). An existing
  `lcm.db`, `-wal`, `-shm` or `-journal` that is already 0600 is no longer
  opened. One that needs tightening is changed through an `O_PATH` descriptor
  on Linux, whose close leaves the locks alone. Where no such lock-safe path
  exists (macOS), LCM refuses to open the store and names the file to
  `chmod 600`. Creating a new database file still uses `O_CREAT|O_EXCL`, and
  symlink and hardlink rejection is unchanged. From upstream pull request 693
  by RitwickVerma.

## v1.0.0-rc.1 - 2026-09-03

### Highlights

- Harden untrusted prompt, externalized-payload, dependency, and SQLite file
  boundaries while keeping optional assertion, query-view, pre-answer evidence,
  embedding, and adaptive-retrieval paths disabled by default (#557).
- Preserve active-runtime slash-command routing and durable cumulative
  compaction telemetry across session rollover, restart, concurrent updates,
  and response-hook persistence (#526).
- Make concurrent startup safer by serializing deep FTS bootstrap repair and by
  reconciling legitimate transient SQLite rollback-journal disappearance
  without relaxing stable symlink, hardlink, or path-swap rejection (#570,
  `c368323`).

### Changed

- #526 binds slash commands to the active runtime and makes cumulative
  compaction counts durable across restart and session rollover.
- #557 adds exact 900,000-token caps for the three proven bare Codex routes on
  `openai-codex`, publishes the host-owned dependency assurance contract, and
  hardens prompt, payload, storage, backup, and sidecar boundaries.
- #570 serializes constructor-time FTS repair, rechecks the complete FTS state
  after acquiring ownership, and preserves caller-owned transaction behavior.
- `c368323` tolerates only verified transient rollback-journal disappearance or
  unlink windows during SQLite artifact restriction. It also replaces a
  scheduler-sensitive Voyage timing assertion with deterministic bounded-return
  and exactly-once-dispatch synchronization; production provider behavior is
  unchanged.

### Upgrade and rollback notes

- This is a prerelease candidate, not the stable v1.0.0 release. The tag-driven
  workflow marks it as a prerelease and does not make it the latest release.
- Before updating, use `/lcm backup` while Hermes is live, or stop every SQLite
  writer and copy `lcm.db`, `lcm.db-wal`, and `lcm.db-shm` together as one
  quiescent snapshot. Update the plugin, restart Hermes, send one normal
  message, then verify `plugin_version: 1.0.0-rc.1` and the expected database
  path with `lcm_status`.
- The core schema remains version 5. No manual migration or embedding backfill
  is required, and a stock/default-off upgrade creates no optional feature
  tables. Restore the pre-upgrade snapshot before downgrading if an optional
  store was enabled after the update.

## v0.21.0-rc2 - 2026-08-05

### Changed

- #492 corrects the optional `tiktoken` trajectory-state chunking path to
  preserve UTF-8 character boundaries while keeping each decoded chunk within
  its token budget. If the budget cannot contain one complete Unicode
  character, the path fails explicitly instead of emitting replacement
  characters.

## v0.21.0-rc1 - 2026-08-03

### Highlights

- Add the trajectory/experience-memory subsystem and the opt-in assertion,
  evidence, query-view, and adaptive-retrieval surfaces delivered by the
  consolidated wave-1 merge (#436).
- Keep the core SQLite schema at version 5. New feature stores use additive,
  named migrations in the same profile database, while disabled/default-off
  installs do not create optional assertion, query-view, or embedding tables.
- Improve large-store and startup behavior with bounded vector/metadata work,
  lock-contention retry during WAL conversion, and deferred temporal-rollup
  maintenance (#361, #440, #446, #447).

### Changed

- #436 adds the consolidated trajectory/experience-memory, retrieval,
  exact-evidence, citable-delivery, privacy, scale, and release-validation wave.
  Its committed benchmark results are directional evidence for the documented
  harness and corpus, not universal provider or workload guarantees.
- #361 retries WAL conversion when connection setup meets lock contention.
- #440 moves temporal-rollup maintenance off the session-start critical path;
  bounded background work is eventual and `lcm_recent` retains its fallback.
- #446 and #447 batch large fixture setup for embedding/vector metadata release
  coverage without changing runtime behavior.

### Upgrade notes

- Back up `lcm.db`, update the plugin checkout, restart Hermes, send one normal
  message, then verify `plugin_version: 0.21.0-rc1` and the expected database
  path with `lcm_status`. The core schema remains version 5.
- No manual core migration or embedding backfill is required from v0.20.0.
- Query/evidence tool schemas are exposed after upgrade, but assertion
  extraction, assertion storage, query-view storage, pre-answer evidence, and
  adaptive retrieval remain opt-in. Review provider/privacy boundaries before
  enabling model- or embedding-backed paths.

## v0.20.0 - 2026-07-23

Release focus: Lossless-Claw parity plus the merged cross-session recall and temporal retrieval stack.

- Completed the five selected Lossless-Claw parity behaviors: recoverable active-replay stubs for large externalized tool results; token-bounded fresh tails that preserve the newest message and complete tool-call/result groups; dry-run-first historical tool-output backfill with guarded rollback; bounded active-session externalized-payload search with strict ownership and recoverability checks; and bounded atomic threshold full sweeps with one final active-context publication. (#380, #381, #382, #413)
- Shipped the merged #413 recall and temporal surface: `lcm_recall`, `lcm_recent`, and `lcm_load_session`; semantic and hybrid retrieval over summaries and message chunks; temporal rollups with bounded fallback; optional proactive recall; and the corresponding benchmark and reproduction documentation.
- Release boundary: stock installs keep large-output externalization, active-replay stubbing, embeddings, temporal rollups, proactive recall, and threshold full sweeps disabled by default. Payload search requires explicit `content_scope`; historical backfill remains an operator-invoked, dry-run-first command. Committed benchmark results are directional evidence under their documented model and harness, not a universal provider-parity claim. This release does not include the later work tracked in #423, #434, or #436.

## v0.19.0 - 2026-07-07

Release focus: data-safety hardening, operator diagnostics, import tooling, benchmarking, and the WS5 engine decomposition.

- Hardened lossless storage and replay boundaries: GC tombstones preserve surrounding text, ingest failures surface in status/doctor, ignored-message drops are counted, persisted Hermes tool outputs and redacted durable retries replay losslessly, and auxiliary bypass/session fallback edge cases are covered. (#298, #308, #310, #312, #313)
- Strengthened storage and downgrade safety with serialized lifecycle/DAG writes, monotonic frontiers, path-contained externalized payloads, ReDoS-safe redaction, wrapped-base64 handling, a summary spend guard, and a schema-too-new open guard. (#300, #301, #302)
- Added operator and migration surfaces: read-only `lcm_inspect`, JSONL session export import, compression no-op status, compaction telemetry, benchmark-backed preset validation, and steady-state hot-path benchmarks. (#295, #303, #306, #307, #309, #320)
- Added CI-backed ruff linting and release/validation-friendly tooling updates, including follow-up JSONL import hardening and metadata JSON access through `MessageStore`. (#314, #315, #316)
- Began and documented the behaviour-preserving WS5 decomposition of the ~9k-line `engine.py`: stateful method clusters became `*Mixin` classes (`compaction.py`, `reconcile.py`, `aux_session.py`, `placeholder_ledger.py`) mixed back into `LCMEngine`, and pure/helper groups became plain modules (`engine_registry.py`, `codex_routing.py`, `sqlite_util.py`, `runtime_identity.py`, `message_analysis.py`). (#323, #324, #325, #326, #327, #328, #329, #330, #331, #332, #333, #334, #335, #336, #337, #338, #339)

## v0.18.1 - 2026-06-30

Release focus: compaction privacy, clone/hook integrity, doctor signal accuracy, and model-context safety.

- Excluded ignored backlog and stripped injected context before compaction, preventing ignored or synthetic context from entering LCM summaries. (#283, #282)
- Preserved Discord lane metadata, active LCM clone resolution, and context metadata through cloned engines and post hooks. (#292, #293, #289)
- Hardened runtime identity, raw tool call integrity refs, payload integrity checks, and doctor path/lifecycle diagnostics. (#281, #278, #279, #291, #273, #280)
- Updated Codex OAuth effective context window safety defaults. (#274, #276)
- Completed focus-topic demotion behavior and preserved raw session ownership across compression rollover. (#268, #269)
- Refreshed operator docs, community-health files, and release-validation guidance. (#272)

## v0.18.0 - 2026-06-18

Release focus: retrieval depth, durability, status provenance, and long-session correctness.

- Added recursive evidence support for `lcm_expand_query`, improving synthesized answers from expanded LCM context. (#266)
- Hardened externalized payload durability. (#265)
- Avoided duplicate ingest protection work on hot paths. (#262)
- Aggregated DAG status stats for cheaper health surfaces. (#264)
- Preserved source lineage after long sessions. (#263)
- Surfaced LCM config provenance in runtime status. (#261)
- Fixed per-turn ingest for WebUI sessions and batch timestamp deduplication. (#260)

## v0.17.0 - 2026-06-14

Release focus: automatic focus-topic derivation and lifecycle hygiene.

- Added auto-derived focus topics during compression.
- Added empty lifecycle-row garbage collection to prevent unbounded accumulation. (#256)
- Improved runtime context indicators.

## v0.16.x - 2026-06

Release focus: engine isolation, WAL durability, database-path clarity, and startup cost control.

- Isolated LCM engine state per agent. (#247)
- Preferred bound sessions on sibling chains when the host has zero DAG.
- Tuned compaction defaults and clarified context-threshold ownership. (#245)
- Clarified `LCM_DATABASE_PATH` override behavior. (#249)
- Hardened WAL durability and graceful-close checkpoints. (#237)
- Throttled startup FTS integrity checks to reduce launch time. (#236)

## Links

- GitHub Releases: https://github.com/stephenschoettler/hermes-lcm/releases
- Release workflow: [`.github/workflows/release.yml`](.github/workflows/release.yml)
- Validation expectations: [`CONTRIBUTING.md`](CONTRIBUTING.md)
