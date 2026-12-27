from dataclasses import dataclass
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sqlite3
import stat

from .providers import Message
from .windows_protection import Protector, ProtectionError, wipe


class UnsafeStorage(ValueError):
    pass


def local_state_directory() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if (not local or not Path(local).is_absolute() or ".." in Path(local).parts
            or Path(local).drive.startswith("\\\\")):
        raise UnsafeStorage("LOCALAPPDATA is unavailable. Start with --ephemeral.")
    candidate = Path(local) / "JARVIS Omega Community"
    roots = [Path(value).resolve() for key, value in os.environ.items()
             if key.casefold().startswith("onedrive") and value and Path(value).is_absolute()]
    roots.extend(path.resolve() for path in Path.home().glob("OneDrive*") if path.is_dir())
    resolved = candidate.resolve()
    if any(resolved.is_relative_to(root) for root in roots):
        raise UnsafeStorage("JARVIS data would be stored under OneDrive.")
    state_files = ("history.sqlite", "history.sqlite-journal", "history.sqlite-wal",
                   "history.sqlite-shm", "events.log", "events.log.1", "events.log.2", "Screenshots")
    for path in (candidate, *candidate.parents, *(candidate / name for name in state_files)):
        try:
            info = path.lstat()
            attrs = getattr(info, "st_file_attributes", 0)
            if (path.is_symlink() or attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1)):
                raise UnsafeStorage(f"JARVIS data path contains a link or reparse point: {path}")
        except FileNotFoundError:
            continue
    return candidate


@dataclass(frozen=True)
class Turn:
    user: str
    reply: str


def check_database(path: Path):
    if not path.is_absolute() or ".." in path.parts or path.drive.startswith("\\\\"):
        raise UnsafeStorage("A local absolute storage path is required.")
    if any(path.is_relative_to(Path(value).resolve()) for key, value in os.environ.items()
           if key.lower().startswith("onedrive") and value and Path(value).is_absolute()):
        raise UnsafeStorage("Storage cannot be in OneDrive.")
    for item in (*path.parents, path, *(Path(str(path) + suffix) for suffix in ("-journal", "-wal", "-shm"))):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        if (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or stat.S_ISLNK(info.st_mode) or (stat.S_ISREG(info.st_mode) and info.st_nlink != 1)):
            raise UnsafeStorage("Redirected or multiply linked storage path.")


def configure_database(db):
    db.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
    db.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION, False)
    db.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_TRIGGER, False)
    db.setconfig(sqlite3.SQLITE_DBCONFIG_ENABLE_VIEW, False)
    db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("PRAGMA temp_store=MEMORY")
    db.execute("PRAGMA secure_delete=ON")
    db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 4 * 1024 * 1024)


def protected_database(path, purpose, schema):
    check_database(path)
    exists = path.exists()
    if not exists:
        with path.open("xb"):
            pass
    check_database(path)
    db = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=3)
    try:
        configure_database(db)
        db.execute("BEGIN IMMEDIATE")
        objects = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"))
        settings = "CREATE TABLE protection (id INTEGER PRIMARY KEY CHECK(id=1), wrapped BLOB NOT NULL)"
        if not exists:
            protector = Protector.create(purpose)
            db.execute(settings)
            db.execute(schema)
            db.execute("INSERT INTO protection VALUES (1,?)", (protector.wrapped_key,))
        else:
            if objects != {"protection": settings, schema.split()[2]: schema}:
                raise UnsafeStorage("Unrecognised or legacy database. An approved migration is required.")
            row = db.execute("SELECT wrapped FROM protection WHERE id=1").fetchone()
            if row is None or type(row[0]) is not bytes or not 32 <= len(row[0]) <= 4096:
                raise ProtectionError()
            protector = Protector(purpose, row[0])
        db.commit()
        return db, protector
    except BaseException:
        db.close()
        raise


class History:
    SCHEMA = "CREATE TABLE turns (id INTEGER PRIMARY KEY AUTOINCREMENT, sealed BLOB NOT NULL)"

    def __init__(self, database: Path | str = ":memory:"):
        if database == ":memory:":
            self._db = sqlite3.connect(":memory:")
            self._db.execute(self.SCHEMA)
            self._protector = None
        else:
            self._db, self._protector = protected_database(Path(database), b"conversation", self.SCHEMA)

    def _decode(self, index, data):
        try:
            if self._protector:
                with self._protector.open(str(index).encode(), data) as clear:
                    pair = json.loads(clear)
            else:
                pair = json.loads(data)
            if type(pair) is not list or len(pair) != 2 or not all(type(x) is str for x in pair):
                raise ProtectionError()
            return pair
        except (ValueError, TypeError):
            raise ProtectionError() from None

    def recent(self, byte_budget: int = 1400) -> list[Message]:
        turns = []
        for index, data in self._db.execute("SELECT id,sealed FROM turns ORDER BY id DESC LIMIT 8"):
            user, reply = self._decode(index, data)
            byte_budget -= len(user.encode()) + len(reply.encode()) + 48
            if byte_budget < 0:
                break
            turns.append(Turn(user, reply))
        return [Message(role, content) for turn in reversed(turns)
                for role, content in (("user", turn.user), ("assistant", turn.reply))]

    def add(self, user: str, reply: str) -> None:
        if not isinstance(user, str) or not isinstance(reply, str):
            raise ValueError("Expected a pair of messages.")
        raw = bytearray(json.dumps([user, reply], ensure_ascii=False).encode())
        try:
            with self._db:
                index = self._db.execute("INSERT INTO turns (sealed) VALUES (zeroblob(0))").lastrowid
                data = self._protector.seal(str(index).encode(), raw) if self._protector else raw
                self._db.execute("UPDATE turns SET sealed=? WHERE id=?", (data, index))
        finally:
            wipe(raw)

    def clear(self) -> None:
        with self._db:
            self._db.execute("DELETE FROM turns")

    def close(self) -> None:
        self._db.close()


def configure_logging(directory: Path | None) -> None:
    logger = logging.getLogger("jarvis_omega")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    handler = (RotatingFileHandler(directory / "events.log", maxBytes=128_000,
                                   backupCount=2, encoding="utf-8")
               if directory else logging.NullHandler())
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
