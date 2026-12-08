"""Regression coverage: hardening SQLite artifacts must not drop a live connection's locks.

POSIX advisory locks belong to the *process*, not the descriptor: closing ANY
descriptor that refers to a file silently releases every lock the process holds
on it (https://www.sqlite.org/howtocorrupt.html, section 2.2). The artifact
hardening helpers used to ``os.open``/``os.close`` the database and its
``-wal``/``-shm`` sidecars on every store construction. Inside a process that
already held SQLite connections (a long-lived gateway), that cancelled the
connections' locks; the next sibling process to close its own connection then
took the exclusive lock, checkpointed, and *unlinked* the ``-wal``/``-shm`` the
gateway was still using. New openers recreated them, so two generations wrote
one database file and the file's page versions diverged.

Private (0600) artifacts are the steady state. These tests assert the
observable consequence for it (a sibling process opening and closing the
database must not unlink or replace a live holder's sidecars), that existing
private artifacts are left unopened, and that creation stays exclusive and
private. Tightening a looser mode, and refusing where no lock-safe chmod
exists, is covered by ``test_sqlite_lock_retention.py`` and
``test_storage_permissions.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys

import pytest

import hermes_lcm.sqlite_util as sqlite_util_module
from hermes_lcm.store import MessageStore

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX fcntl lock semantics")

_HELPERS = ["_restrict_existing_sqlite_artifacts", "_prepare_private_sqlite_file"]

_SIBLING = (
    "import sqlite3, sys\n"
    "c = sqlite3.connect(sys.argv[1])\n"
    "c.execute('PRAGMA journal_mode=WAL')\n"
    "c.execute('SELECT count(*) FROM sqlite_master').fetchone()\n"
    "c.close()\n"
)


def _sibling_opens_and_closes(db_path: Path) -> None:
    """Model a short-lived CLI/health-probe process touching the same database."""
    subprocess.run([sys.executable, "-c", _SIBLING, str(db_path)], check=True, timeout=60)


def _identity(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino)


def _artifacts(db_path: Path) -> list[Path]:
    return [db_path, db_path.with_name(db_path.name + "-wal"), db_path.with_name(db_path.name + "-shm")]


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def _wal_holder(db_path: Path) -> sqlite3.Connection:
    """A connection with live WAL state, like the gateway's long-lived store."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE IF NOT EXISTS t (k TEXT PRIMARY KEY, v TEXT)")
    conn.execute("INSERT OR REPLACE INTO t VALUES ('a', '1')")
    conn.commit()
    conn.execute("SELECT count(*) FROM t").fetchone()
    for artifact in _artifacts(db_path):
        os.chmod(artifact, 0o600)
    return conn


def _assert_generation_survives_sibling(db_path: Path, holder: sqlite3.Connection) -> None:
    wal = db_path.with_name(db_path.name + "-wal")
    shm = db_path.with_name(db_path.name + "-shm")
    before = (_identity(wal), _identity(shm))
    assert None not in before, "holder must have live -wal/-shm before the probe"

    _sibling_opens_and_closes(db_path)

    after = (_identity(wal), _identity(shm))
    assert after == before, (
        "a sibling process opening/closing the database unlinked or replaced the "
        "holder's -wal/-shm: the holder's SQLite locks were dropped"
    )
    # The holder is still attached to the one live generation and the file is sound.
    holder.execute("CREATE TABLE IF NOT EXISTS lock_probe (k TEXT PRIMARY KEY)")
    holder.execute("INSERT OR REPLACE INTO lock_probe VALUES ('after-sibling')")
    holder.commit()
    assert holder.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_control_sibling_close_leaves_live_wal_generation_alone(tmp_path):
    """Sanity: with no stray descriptor work, the sibling must not disturb the holder."""
    db_path = tmp_path / "lcm.db"
    holder = _wal_holder(db_path)
    try:
        _assert_generation_survives_sibling(db_path, holder)
    finally:
        holder.close()


@pytest.mark.parametrize("helper", _HELPERS)
def test_artifact_hardening_does_not_strand_live_wal_generation(tmp_path, helper):
    db_path = tmp_path / "lcm.db"
    holder = _wal_holder(db_path)
    try:
        getattr(sqlite_util_module, helper)(db_path)
        assert {p.name: _mode(p) for p in _artifacts(db_path)} == {
            p.name: 0o600 for p in _artifacts(db_path)
        }
        _assert_generation_survives_sibling(db_path, holder)
    finally:
        holder.close()


def test_second_store_in_same_process_does_not_strand_first_stores_wal(tmp_path):
    """The production shape: gateway holds a store, a cron job builds another."""
    db_path = tmp_path / "lcm.db"
    first = MessageStore(db_path)
    try:
        first.append("s", {"role": "user", "content": "alpha"})
        first.commit()
        second = MessageStore(db_path)  # _init_db re-runs the artifact hardening
        try:
            assert all(_mode(p) == 0o600 for p in _artifacts(db_path))
            _assert_generation_survives_sibling(db_path, first.connection)
        finally:
            second.close()
    finally:
        first.close()


def test_prepare_never_opens_existing_private_artifacts(tmp_path, monkeypatch):
    """Mechanism: no descriptor on an existing private db/-wal/-shm means no lock can be dropped."""
    db_path = tmp_path / "lcm.db"
    holder = _wal_holder(db_path)
    try:
        names = {p.name for p in _artifacts(db_path)}
        opened: list[str] = []
        real_open = os.open

        def recording_open(path, flags, mode=0o777, *, dir_fd=None):
            opened.append(os.path.basename(os.fspath(path)))
            if dir_fd is None:
                return real_open(path, flags, mode)
            return real_open(path, flags, mode, dir_fd=dir_fd)

        monkeypatch.setattr(sqlite_util_module.os, "open", recording_open)
        sqlite_util_module._prepare_private_sqlite_file(db_path)

        assert not names.intersection(opened), (
            f"_prepare_private_sqlite_file opened existing SQLite artifacts: "
            f"{sorted(names.intersection(opened))}"
        )
        assert all(_mode(p) == 0o600 for p in _artifacts(db_path))
    finally:
        holder.close()


def test_already_private_artifacts_are_not_touched_at_all(tmp_path, monkeypatch):
    """Steady state: nothing to tighten means no open and no chmod."""
    db_path = tmp_path / "lcm.db"
    holder = _wal_holder(db_path)
    try:
        calls: list[str] = []
        real_chmod = os.chmod

        def recording_chmod(path, mode, **kwargs):
            calls.append(os.fspath(path))
            return real_chmod(path, mode, **kwargs)

        monkeypatch.setattr(sqlite_util_module.os, "chmod", recording_chmod)
        sqlite_util_module._restrict_existing_sqlite_artifacts(db_path)
        assert calls == []
    finally:
        holder.close()


@pytest.mark.parametrize("umask", [0o022, 0o077, 0o277])
def test_new_database_file_is_created_exclusively_and_private(tmp_path, monkeypatch, umask):
    """Creation is the one place a descriptor is acceptable: the file does not exist yet.

    ``O_EXCL`` guarantees the inode is brand new, so no process (this one
    included) can hold an SQLite lock on it before our descriptor exists.
    """
    db_path = tmp_path / "fresh" / "lcm.db"
    db_path.parent.mkdir(mode=0o700)
    flags_seen: list[tuple[str, int]] = []
    real_open = os.open

    def recording_open(path, flags, mode=0o777, *, dir_fd=None):
        flags_seen.append((os.path.basename(os.fspath(path)), flags))
        if dir_fd is None:
            return real_open(path, flags, mode)
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(sqlite_util_module.os, "open", recording_open)
    previous = os.umask(umask)
    try:
        sqlite_util_module._prepare_private_sqlite_file(db_path)
    finally:
        os.umask(previous)

    creates = [flags for name, flags in flags_seen if name == db_path.name]
    assert len(creates) == 1
    assert creates[0] & os.O_CREAT and creates[0] & os.O_EXCL
    assert _mode(db_path) == 0o600
    assert db_path.stat().st_size == 0

    # A second call now sees an existing file and must not open it again.
    flags_seen.clear()
    sqlite_util_module._prepare_private_sqlite_file(db_path)
    assert [name for name, _ in flags_seen if name == db_path.name] == []


def test_restrict_does_not_create_missing_artifacts(tmp_path):
    db_path = tmp_path / "lcm.db"
    sqlite_util_module._restrict_existing_sqlite_artifacts(db_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_symlinked_artifact_is_refused_without_touching_target(tmp_path, suffix):
    db_path = tmp_path / "lcm.db"
    target = tmp_path / "unrelated.txt"
    target.write_text("shared", encoding="utf-8")
    target.chmod(0o644)
    (tmp_path / ("lcm.db" + suffix)).symlink_to(target)

    with pytest.raises(OSError, match="SQLite artifact"):
        sqlite_util_module._restrict_existing_sqlite_artifacts(db_path)

    assert _mode(target) == 0o644


@pytest.mark.parametrize("suffix", ["", "-wal", "-shm", "-journal"])
def test_hardlinked_artifact_is_refused_without_touching_target(tmp_path, suffix):
    db_path = tmp_path / "lcm.db"
    target = tmp_path / "unrelated.txt"
    target.write_text("shared", encoding="utf-8")
    target.chmod(0o644)
    os.link(target, tmp_path / ("lcm.db" + suffix))

    with pytest.raises(OSError, match="SQLite artifact"):
        sqlite_util_module._restrict_existing_sqlite_artifacts(db_path)

    assert _mode(target) == 0o644
