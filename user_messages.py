"""The messages people sent in a chat, kept word for word through every compaction.

A summary paraphrases, and later compactions summarize the summary, so a condition
inside a request or an approval can get lost. With ``kept_user_messages_max_tokens``
set, the engine places the block built here above the summaries.

The source is the host's own record (``state.db``), read-only. The role ``user`` does
not mean that a person wrote a message: hosts also use it for background results,
reminders and summaries. Only the first row of a message reliably says which it is,
because the copies that a compaction makes can lose that mark.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

from .reconcile import _PRESERVED_OBJECTIVE_CONTEXT_PREFIX, _SUMMARY_LABEL_RE
from .tokens import count_tokens

# Chats that no person writes in. They keep the single preserved objective.
_UNATTENDED_SOURCES = frozenset({"batch", "cron", "curator", "kanban", "oneshot", "subagent", "tool", "webhook"})
_STEER_KIND = "steer"  # a person's message that the host delivered in the middle of a turn
_SILENT_REPLIES = ("", "[SILENT]", "SILENT", "NO_REPLY", "NO REPLY")

# How the host writes its own text into a user row, and around the words of a person.
_STRUCTURED_BODY = "\x00json:"
_HOST_TEXT = (
    _PRESERVED_OBJECTIVE_CONTEXT_PREFIX,
    "[System:",
    "[Cron delivery: ",
    "[Webhook delivery: ",
    "[Your active task list was preserved across context compression]",
    "Continue from the compressed conversation context above.",
    "You just executed tool calls but returned an empty response.",
    "You've reached the maximum number of tool-calling iterations allowed.",
)
_BATCH_LABEL_RE = re.compile(r"^\[(User message|Internal notification, not user input)\]\n", re.MULTILINE)
_STEER_MARKER_RE = re.compile(r"\[OUT-OF-BAND USER MESSAGE[^\]]*\]\n?|\n?\[/OUT-OF-BAND USER MESSAGE\]")
_NOTE_RE = re.compile(r"\[Note: [^\n]*\]\n\n")
# One line for each file that came with the message. They stand above the pasted context.
_FILE_NOTES_RE = re.compile(r"(?:\[The user (?:sent|attached) [^\n]*\]\n\n)*")
_REPLY_POINTER_RE = re.compile(
    r"\[Replying to(?: your previous message| an earlier scheduled cron delivery \([^)\n]*\))?: "
    r'"(.*?)"\]\n\n',
    re.DOTALL,
)
_PASTED_CONTEXT = (
    "[Context around the replied-to message]",
    "[Messages prefixed with [unverified]",
    "[Recent channel messages]",
    "[Thread context",
)
_END_OF_PASTED_CONTEXT = "\n[New message]\n"

_SHORT_REPLY_CHARS = 200
_ANSWERED_CHARS = 2_000
# What a full block keeps of (an answered message, a later message); 0 keeps all of a later message.
_STEPS = ((_ANSWERED_CHARS, 0), (500, 0), (500, 2_000), (0, 2_000))
_GAP_TOKENS = 80

KEPT_MESSAGES_OPENING = (
    f"{_PRESERVED_OBJECTIVE_CONTEXT_PREFIX}\n"
    "These are the messages that people sent earlier in this conversation, oldest first and word for word."
)
_HOW_TO_READ = (
    " <answers> quotes the end of the message that a short reply answered; the person who replied did not write it."
    " Where a summary says it differently, this wording counts for what was asked, approved or excluded. This is a"
    " record, not a list of new requests: most of it is done, and a later message overrides an earlier one."
)
# What would read as a tag of this block, or as the label of a summary below it. A quoted reply can hold text
# from a web page or an email that was written to pass as the words of a person.
_STRUCTURE_RE = re.compile(rf"<(?=/?(?i:user_message|answers)\b)|(?={_SUMMARY_LABEL_RE.pattern})\[")
_NEWEST_IS_HERE = " No newer message from a person follows, so the work for the last one here may still be running."


@dataclass(frozen=True)
class UserMessage:
    uid: Any
    sent_at: float
    text: str
    answered: str = ""


def _plain_text(content: Any) -> str:
    """Return the text of a message body without its images."""
    if isinstance(content, str):
        if not content.startswith(_STRUCTURED_BODY):
            return content
        try:
            content = json.loads(content[len(_STRUCTURED_BODY):])
        except ValueError:
            return ""
    if not isinstance(content, list):
        return ""
    texts = (part.get("text") if isinstance(part, dict) else part for part in content)
    return "\n".join(text for text in texts if isinstance(text, str))


def person_words(text: str, people_in_batch: int = 1) -> tuple[str, str]:
    """Return what a person typed and the message it replies to, without what the host put around it.

    Both are empty for text that the host wrote.
    """
    text = text.strip()
    if text.startswith(_HOST_TEXT) or _SUMMARY_LABEL_RE.match(text):
        return "", ""
    if _BATCH_LABEL_RE.match(text):
        parts = _BATCH_LABEL_RE.split(text)[1:]
        own = [person_words(body) for label, body in zip(parts[::2], parts[1::2]) if label == "User message"]
        if len(own) > people_in_batch:
            # A notice quotes text from outside that has this label. Nothing tells the parts apart.
            return "", ""
        return "\n\n".join(words for words, _ in own if words), next((said for _, said in reversed(own) if said), "")
    text = _STEER_MARKER_RE.sub("", text).strip()
    if note := _NOTE_RE.match(text):
        text = text[note.end():]
    files = _FILE_NOTES_RE.match(text)[0]
    text = text[len(files):]
    pointer = _REPLY_POINTER_RE.match(text)
    if pointer:
        text = text[pointer.end():]
    if pointer or text.startswith(_PASTED_CONTEXT):
        # The last label is the host's: other people's messages, which can contain it too, come before.
        text = text.rpartition(_END_OF_PASTED_CONTEXT)[2]
    return (files + text).strip(), pointer[1].strip() if pointer else ""


def is_from_person(message: dict[str, Any]) -> bool:
    """Return whether a person wrote this message of the active context."""
    return (
        message.get("role") == "user"
        and (message.get("display_kind") or _STEER_KIND) == _STEER_KIND
        and bool(person_words(_plain_text(message.get("content")))[0])
    )


def _people_in_batch(metadata: str | None) -> int:
    """Return how many messages from people the host joined into one row."""
    try:
        submissions = json.loads(metadata or "{}").get("submission_ids")
    except (AttributeError, ValueError):
        submissions = None
    return len(submissions) if isinstance(submissions, list) and submissions else 1


def _reply_before(db: sqlite3.Connection, session_id: str, row_id: int) -> str:
    """Return the last visible reply before this row. A reply counts while any copy of it does."""
    row = db.execute(
        f"""
        SELECT content FROM messages AS reply
        WHERE session_id = ? AND id < ? AND role = 'assistant' AND COALESCE(display_kind, '') = ''
          AND TRIM(content) NOT IN ({", ".join("?" * len(_SILENT_REPLIES))})
          AND (active OR compacted OR EXISTS (
              SELECT 1 FROM messages AS copy
              WHERE copy.session_id = reply.session_id AND copy.message_uid = reply.message_uid
                AND (copy.active OR copy.compacted)))
        ORDER BY id DESC LIMIT 1
        """,
        (session_id, row_id, *_SILENT_REPLIES),
    ).fetchone()
    return _plain_text(row["content"]).strip() if row else ""


def read_user_messages(state_db: Path, session_id: str) -> list[UserMessage] | None:
    """Return every message that a person sent in this chat, oldest first.

    ``None`` means that no person writes in this chat, or that the host does not know it.
    """
    with closing(sqlite3.connect(f"{state_db.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        chat = db.execute("SELECT source FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if chat is None or chat["source"] in _UNATTENDED_SOURCES:
            return None
        copies: dict[Any, list[sqlite3.Row]] = {}
        for row in db.execute(
            "SELECT id, message_uid, display_kind, _compressed_summary, active, compacted, timestamp"
            " FROM messages WHERE session_id = ? AND role = 'user' ORDER BY id",
            (session_id,),
        ):
            copies.setdefault(row["message_uid"] or row["id"], []).append(row)

        messages: list[UserMessage] = []
        seen: set[tuple[float, str]] = set()
        for uid, rows in copies.items():
            original, newest = rows[0], rows[-1]
            if (
                original["_compressed_summary"]
                or any((row["display_kind"] or _STEER_KIND) != _STEER_KIND for row in rows)
                or not (newest["active"] or newest["compacted"])  # the person took it back
            ):
                continue
            body = db.execute(
                "SELECT content, display_metadata FROM messages WHERE id = ?", (original["id"],)
            ).fetchone()
            text, answered = person_words(_plain_text(body["content"]), _people_in_batch(body["display_metadata"]))
            # Hosts have given copies a new id. Such a copy has the time and the words of its original.
            if not text or (original["timestamp"], text) in seen:
                continue
            seen.add((original["timestamp"], text))
            if len(text) > _SHORT_REPLY_CHARS:
                answered = ""
            elif not answered:
                answered = _reply_before(db, session_id, original["id"])
            messages.append(UserMessage(uid, original["timestamp"], text, answered[-_ANSWERED_CHARS:]))
        return messages


def _shorten(text: str, limit: int) -> str:
    """Cut the middle out of a text that is clearly longer than ``limit`` characters."""
    if len(text) <= limit + 200:
        return text
    half = limit // 2
    return (
        f"{text[:half].rstrip()}\n[… {len(text) - 2 * half:,} characters left out here; lcm_grep finds the full message …]\n"
        f"{text[-half:].lstrip()}"
    )


def _sent(message: UserMessage) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(message.sent_at))


def _entry(message: UserMessage, answered_chars: int) -> str:
    answered = message.answered
    if len(answered) > answered_chars:
        answered = "… " + answered[-answered_chars:].partition(" ")[2] if answered_chars else ""
    answered, text = (_STRUCTURE_RE.sub(r"\g<0> ", part) for part in (answered, message.text))
    quote = f"<answers>{answered}</answers>\n" if answered else ""
    return f'<user_message sent="{_sent(message)}">\n{quote}{text}\n</user_message>'


def render_user_messages(messages: Sequence[UserMessage], max_tokens: int, *, newest_is_here: bool = False) -> str:
    """Return the block for these messages, or an empty string without any.

    Over the limit, quoted answers give way first and long later messages are shortened. Then the oldest
    messages after the first one go. The first message stays, without its middle if it takes over half the limit.
    """
    if not messages:
        return ""
    opening = KEPT_MESSAGES_OPENING + _HOW_TO_READ + (_NEWEST_IS_HERE if newest_is_here else "")
    room = max_tokens - count_tokens(opening)
    first, *later = messages
    for answered_chars, later_chars in _STEPS:
        shown = [replace(m, text=_shorten(m.text, later_chars)) if later_chars else m for m in later]
        entries = [_entry(message, answered_chars) for message in (first, *shown)]
        sizes = [count_tokens(entry) + 1 for entry in entries]
        if sum(sizes) <= room:
            return "\n\n".join([opening, *entries])

    room -= _GAP_TOKENS
    kept_chars = len(first.text)
    while sizes[0] > room // 2 and kept_chars > 200:
        kept_chars = int(kept_chars * min(0.9, room / 2 / sizes[0]))
        entries[0] = _entry(replace(first, text=_shorten(first.text, kept_chars)), 0)
        sizes[0] = count_tokens(entries[0]) + 1
    gone = 0
    while gone < len(later) and sizes[0] + sum(sizes[1 + gone:]) > room:
        gone += 1
    if gone:
        entries[1:1 + gone] = [
            f"[{gone} more messages from people, sent {_sent(later[0])} to {_sent(later[gone - 1])}, are left out here."
            " lcm_grep and lcm_load_session find them.]"
        ]
    return "\n\n".join([opening, *entries])
