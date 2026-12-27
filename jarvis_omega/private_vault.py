"""Future trusted adapters only. No chat, shell, clipboard or credential-manager endpoint."""
from contextlib import closing
from enum import Enum
from hashlib import sha256

from .guardian import Guardian, Origin, require_native
from .storage import local_state_directory, protected_database


class Slot(Enum):
    API_KEY = "provider API key"
    SERVICE_TOKEN = "service credential"
    PERSONAL_PROFILE = "personal profile"


class PrivateVault:
    """One local decision per use. Consumers receive a short-lived, read-only view."""
    SCHEMA = "CREATE TABLE entries (slot BLOB PRIMARY KEY, sealed BLOB NOT NULL)"

    def __init__(self, guardian: Guardian):
        self.guardian = guardian

    def _operate(self, slot, action, description, confirm, operation):
        if not isinstance(slot, Slot):
            raise ValueError("Unknown protected field.")
        key = sha256(slot.name.encode("ascii")).digest()

        def approved():
            require_native(action)
            directory = local_state_directory()
            directory.mkdir(exist_ok=True)
            db, protector = protected_database(directory / "private.sqlite", b"private-vault", self.SCHEMA)
            with closing(db), db:
                return operation(db, protector, key)

        return self.guardian.run(action, approved, origin=Origin.BUTTON, confirm=confirm,
                                 description=f"{description} {slot.value} on this PC?")

    def store(self, slot, value, *, confirm):
        if not isinstance(value, bytes) or not 1 <= len(value) <= 65536:
            raise ValueError("Expected a non-empty protected value of at most 64 KiB.")

        def store(db, protector, key):
            db.execute("INSERT OR REPLACE INTO entries VALUES (?,?)", (key, protector.seal(key, value)))
            return True
        return self._operate(slot, "vault_store", "Save or replace the", confirm, store)

    def use(self, slot, consumer, *, confirm):
        if not callable(consumer):
            raise TypeError("A trusted local consumer is required.")

        def use(db, protector, key):
            row = db.execute("SELECT sealed FROM entries WHERE slot=?", (key,)).fetchone()
            if not row:
                raise KeyError("No value in this protected field.")
            with protector.open(key, row[0]) as payload:
                with memoryview(payload).toreadonly() as view:
                    try:
                        consumer(view)
                    except Exception:
                        raise RuntimeError("Protected operation failed.") from None
            return True
        return self._operate(slot, "vault_use", "Allow one trusted adapter to use the", confirm, use)

    def remove(self, slot, *, confirm):
        def remove(db, protector, key):
            return db.execute("DELETE FROM entries WHERE slot=?", (key,)).rowcount == 1
        return self._operate(slot, "vault_remove", "Remove the", confirm, remove)
