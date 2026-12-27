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
from typing import Any, Callable, Sequence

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
# Notes about the files that came with a message. Above the words they can describe a picture on many lines;
# then the last line names its file. Below the words, each file has a line.
_FILES_ABOVE_RE = re.compile(r"(?:\[The user (?:sent|attached) (?:an image\b[\s\S]*image_url: )?[^\n]*\]\s*)*")
_FILES_BELOW_RE = re.compile(
    r"(?:(?:^|\n\n?)\[(?:(?:Image|Audio|Video) attached|Video frames from|User sent|screenshot|audio omitted)\b[^\n]*\])+\s*\Z"
)
_FILE_PATH_RE = re.compile(
    r"\b(?:at|attached|image_url|User sent [a-z ]+): ((?:[/~]|\w+:[/\\])[^\n]+?)(?:\. Its | \||(?: ~)?\]$)", re.MULTILINE
)
_NO_CAPTION = ("What do you see in this image?", "What's in this attachment?")
# A skill that a person called: the host puts its whole text in the place of "/name".
_SKILL_CALL_RE = re.compile(r'\[IMPORTANT: The user has invoked the "([^"\n]+)" skill, ')
_SKILL_INSTRUCTION = "The user has provided the following instruction alongside the skill invocation: "
_SKILL_RUNTIME_NOTE = "\n\n[Runtime note:"
# Any other text with this opening is a notice that lost its mark, or skills that a channel or a bundle loads.
_HOST_NOTICE = "[IMPORTANT: "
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

_THEN = "\n\n[Then, while working:] "  # between a finished reply and a later comment in one quote
_SHORT_REPLY_CHARS = 200
_ANSWERED_CHARS = 2_000
# What a full block keeps of (an answered message, a later message); None keeps all of a later message.
_STEPS = ((_ANSWERED_CHARS, None), (500, None), (0, None), (500, 2_000), (0, 2_000))
_GAP_TOKENS = 80

KEPT_MESSAGES_OPENING = (
    f"{_PRESERVED_OBJECTIVE_CONTEXT_PREFIX}\n"
    "These are the messages that people sent earlier in this conversation, oldest first and word for word."
)
_HOW_TO_READ = (
    " <answers> quotes the end of the message that a short reply answered; the person who replied did not write it."
    " Without it, look up what a short reply answered before you count it as an approval."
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
    answered: str = ""  # all of what a short reply answers, or the part of it that the person selected
    files: str = ""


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


def person_words(text: str, people_in_batch: int = 1) -> tuple[str, str, str]:
    """Return what a person typed, the message it replies to and the files that came with it.

    What the host put around the words is left out. All three are empty for text that the host wrote.
    """
    text = text.strip()
    if text.startswith(_HOST_TEXT) or _SUMMARY_LABEL_RE.match(text):
        return "", "", ""
    if _BATCH_LABEL_RE.match(text):
        parts = _BATCH_LABEL_RE.split(text)[1:]
        own = [person_words(body) for label, body in zip(parts[::2], parts[1::2]) if label == "User message"]
        if len(own) > people_in_batch:
            # A notice quotes text from outside that has this label. Nothing tells the parts apart.
            return "", "", ""
        words, said, sent = zip(*own) if own else ((), (), ())
        return "\n\n".join(filter(None, words)), next(filter(None, reversed(said)), ""), ", ".join(filter(None, sent))
    text = _STEER_MARKER_RE.sub("", text).strip()
    if note := _NOTE_RE.match(text):
        text = text[note.end():]
    if skill := _SKILL_CALL_RE.match(text):
        instruction = text.rpartition(_SKILL_INSTRUCTION)[2] if _SKILL_INSTRUCTION in text else ""
        return f"/{skill[1]} {instruction.partition(_SKILL_RUNTIME_NOTE)[0]}".strip(), "", ""
    if text.startswith(_HOST_NOTICE):
        return "", "", ""
    notes = _FILES_ABOVE_RE.match(text)[0]
    text = text[len(notes):]
    pointer = _REPLY_POINTER_RE.match(text)
    if pointer:
        text = text[pointer.end():]
    if pointer or text.startswith(_PASTED_CONTEXT):
        # The last label is the host's: other people's messages, which can contain it too, come before.
        text = text.rpartition(_END_OF_PASTED_CONTEXT)[2]
    if below := _FILES_BELOW_RE.search(text):
        notes += below[0]
        text = text[: below.start()]
        if text.strip() in _NO_CAPTION:
            text = ""
    files = ", ".join(dict.fromkeys(_FILE_PATH_RE.findall(notes)))
    return text.strip(), pointer[1].strip() if pointer else "", files


def is_from_person(message: dict[str, Any]) -> bool:
    """Return whether a person wrote this message of the active context."""
    return (
        message.get("role") == "user"
        and (message.get("display_kind") or _STEER_KIND) == _STEER_KIND
        and any(person_words(_plain_text(message.get("content"))))
    )


def _metadata(stored: str | None) -> dict[str, Any]:
    try:
        metadata = json.loads(stored or "{}")
    except ValueError:
        metadata = None
    return metadata if isinstance(metadata, dict) else {}


def _letters(text: str) -> str:
    return "".join(filter(str.isalnum, text))


def _last_shown(db: sqlite3.Connection, session_id: str, row_id: int) -> list[sqlite3.Row]:
    """Return what the chat showed last before a row: a finished reply and, if work went on after it, the last comment.

    A report that the host delivers into the chat is a user row. A message counts while any copy of it does, but only
    its first copy surely has the time when it came and the mark of a note from the host.
    """
    newest = None
    for row in db.execute(
        f"""
        SELECT first.role, first.content, first.display_kind, first.timestamp, first.tool_calls IS NOT NULL AS is_comment
        FROM messages AS said JOIN messages AS first ON first.id = COALESCE((
            SELECT MIN(id) FROM messages WHERE session_id = said.session_id AND message_uid = said.message_uid), said.id)
        WHERE said.session_id = ? AND said.id < ? AND COALESCE(first.display_kind, '') != 'hidden'
          AND (first.role = 'assistant'
              OR first.content LIKE '[Cron delivery: %' OR first.content LIKE '[Webhook delivery: %')
          AND TRIM(first.content) NOT IN ({", ".join("?" * len(_SILENT_REPLIES))})
          AND (said.active OR said.compacted OR EXISTS (
              SELECT 1 FROM messages AS copy
              WHERE copy.session_id = said.session_id AND copy.message_uid = said.message_uid
                AND (copy.active OR copy.compacted)))
        ORDER BY said.id DESC
        """,
        (session_id, row_id, *_SILENT_REPLIES),
    ):
        newest = newest or row
        if not row["is_comment"]:
            return [row] if row is newest else [row, newest]
    return [newest] if newest else []


def _answered(
    db: sqlite3.Connection, session_id: str, reply: sqlite3.Row, reply_to: Any, clean: Callable[[str, str], str]
) -> str:
    """Return what a short reply answers: the message that it points to, or else what the chat showed last.

    Nothing if the context may not show all of it, or if the person had not seen it when they wrote. With an older
    message in its place, a yes would count for that one.
    """
    reply_to = reply_to if isinstance(reply_to, dict) else {}
    if reply_to.get("row_id"):
        rows = db.execute(
            "SELECT role, content, display_kind, timestamp FROM messages WHERE session_id = ? AND id = ?",
            (session_id, reply_to["row_id"]),
        ).fetchall()
    else:
        rows = _last_shown(db, session_id, reply["id"])
    texts = [_plain_text(row["content"]).strip() for row in rows]
    cleaned = [clean(row["role"], text) for row, text in zip(rows, texts)]
    if (
        not rows
        or not all(cleaned)
        or any(row["display_kind"] for row in rows)  # for example, the note about a failed turn
        or any(row["timestamp"] > reply["timestamp"] for row in rows)  # the reply had waited while the agent worked
    ):
        return ""
    whole, shown = _THEN.join(texts), _THEN.join(cleaned)
    excerpt = str(reply_to.get("excerpt") or "")
    if not excerpt:
        return shown
    # With a direct reply, Desktop stores one line that can lack the Markdown: the message, cut after its start if it
    # is long, or the part that the person selected. A part is safe to show if the filter left all of the message.
    letters, pointed = _letters(whole), _letters(excerpt)
    is_whole = pointed == letters or excerpt.endswith("…") and letters.startswith(pointed)
    if is_whole and rows[0]["role"] == "assistant":
        return shown
    return excerpt if pointed in letters and shown == whole else ""


def read_user_messages(
    state_db: Path, session_id: str, clean: Callable[[str, str], str] = lambda role, text: text
) -> list[UserMessage] | None:
    """Return every message that a person sent in this chat, oldest first.

    ``clean`` gets the role and the text of a stored message and returns what the context may show of it, which is
    nothing for an ignored message. It always sees the whole text: a part can lack what marks a secret in it.
    ``None`` means that no person writes in this chat, or that the host does not know it.
    """
    with closing(sqlite3.connect(f"{state_db.resolve().as_uri()}?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        chat = db.execute("SELECT source FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if chat is None or chat["source"] in _UNATTENDED_SOURCES:
            return None
        copies: dict[Any, list[sqlite3.Row]] = {}
        for row in db.execute(
            "SELECT id, message_uid, display_kind, _compressed_summary, active, compacted, observed, timestamp"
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
                or original["observed"]  # said in a group, but not to the agent
                or any((row["display_kind"] or _STEER_KIND) != _STEER_KIND for row in rows)
                or not (newest["active"] or newest["compacted"])  # the person took it back
            ):
                continue
            body = db.execute(
                "SELECT content, display_metadata FROM messages WHERE id = ?", (original["id"],)
            ).fetchone()
            metadata = _metadata(body["display_metadata"])
            text = clean("user", _plain_text(body["content"]))
            if text and isinstance(metadata.get("typed_ask"), str):
                # The host adds recalled memory and notes to a message with pictures. This is what came before them.
                text = clean("user", metadata["typed_ask"])
            batch = metadata.get("submission_ids")
            text, answered, files = person_words(text, len(batch) if isinstance(batch, list) and batch else 1)
            # Hosts have given copies a new id. Such a copy has the time and the words of its original.
            if not text or (original["timestamp"], text) in seen:
                continue
            seen.add((original["timestamp"], text))
            if len(text) > _SHORT_REPLY_CHARS:
                answered = ""
            elif answered:  # the platform put the whole message in front of the words
                answered = clean("assistant", answered)
            else:
                answered = _answered(db, session_id, original, metadata.get("reply_to"), clean)
            messages.append(UserMessage(uid, original["timestamp"], text, answered, files))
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


def _without_old_confirmation(text: str) -> str:
    """Put the host's note in the place of an old "confirm reboot", as the host does in its own history.

    The host replaces every row that still has one. In this block, that would take the summaries below with it.
    """
    try:
        from agent.replay_cleanup import strip_stale_dangerous_confirmations
    except ImportError:  # a host without this rule
        return text
    row = {"role": "user", "content": text, "timestamp": 0}
    return strip_stale_dangerous_confirmations([row], now=time.time())[0]["content"]


def _sent(message: UserMessage) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(message.sent_at))


def _entry(message: UserMessage, answered_chars: int) -> str:
    answered = message.answered
    if not answered_chars:
        answered = ""
    elif len(answered) > answered_chars:
        end = answered[-answered_chars:]
        answered = "… " + (end.partition(" ")[2] or end)
    answered, text, files = (
        _STRUCTURE_RE.sub(r"\g<0> ", _without_old_confirmation(part)) for part in (answered, message.text, message.files)
    )
    quote = f"<answers>{answered}</answers>\n" if answered else ""
    attached = ' files="{}"'.format(files.replace('"', "'")) if files else ""
    return f'<user_message sent="{_sent(message)}"{attached}>\n{quote}{text}\n</user_message>'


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
