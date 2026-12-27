"""Session policy shared by the CLI, voice UI and owned gesture previews."""
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
import re
from threading import RLock

from .integrations import ApprovalGate, ApprovalRequired, Module
from .content_policy import normalized


class Origin(Enum):
    TYPED = "typed"
    SPOKEN = "spoken"
    BUTTON = "button"


class Denied(PermissionError):
    pass


READ = frozenset({"time", "date", "battery", "status", "volume", "help", "chat"})
REVIEW = frozenset({"site", "close", "screenshot", "shutdown", "restart", "clear", "camera", "v2"})
LOCAL_OPEN = frozenset({"open", "folder"})
VAULT = frozenset({"vault_store", "vault_use", "vault_remove"})
OUTPUT_LOCK = frozenset({"mouse", "scroll", "volume_set", "volume_delta", "mute", "unmute"})
_NATIVE = ContextVar("jarvis_native_action", default=None)
SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:\bBearer\s+\S{12,})|"
    r"\b(?:sk-[a-z0-9_-]{16,}|gh[pousr]_[a-z0-9]{20,}|AKIA[A-Z0-9]{16})\b|"
    r"\b(?:password|passphrase|api[_ -]?key|access[_ -]?token|client[_ -]?secret)\s*[:=]\s*\S+|"
    r"(?:[?&](?:token|secret|signature|auth|key)=\S+|https?://[^/\s?#]+@)",
    re.I)


def secret_like(text):
    return bool(SECRET.search(normalized(text)))


@dataclass
class _Permit:
    action: str
    active: bool = True


def require_native(action):
    permit = _NATIVE.get()
    if action in OUTPUT_LOCK or not permit or not permit.active or permit.action != action:
        raise Denied("This Windows action is locked by Guardian.")


class Guardian:
    """No model-initiated actions. Approval belongs to one request and policy epoch."""
    def __init__(self, gate=None, *, private=False):
        self.gate = gate or ApprovalGate()
        self._lock = RLock()
        self.locked = False
        self.private = private
        self.epoch = 0
        self._stops = []

    def on_stop(self, callback):
        self._stops.append(callback)

    def _transition(self, *, locked=None, private=None):
        with self._lock:
            if private is not None:
                if self.locked:
                    raise Denied("Guardian lockdown is active.")
                if private == self.private:
                    return
                self.private = private
            if locked is not None:
                self.locked = locked
            self.epoch += 1
            self.gate.revoke_all()
        errors = 0
        for stop in self._stops:
            try:
                stop()
            except Exception:
                errors += 1
        if errors:
            raise Denied("Policy applied. Check devices manually, a stop request failed.")

    def lockdown(self):
        self._transition(locked=True)

    def unlock(self, *, operator_confirmed):
        if operator_confirmed is not True:
            raise Denied("Local confirmation required.")
        self._transition(locked=False)

    def privacy(self, enabled, *, operator_confirmed=False):
        if type(enabled) is not bool or (not enabled and operator_confirmed is not True):
            raise Denied("Local confirmation required.")
        self._transition(private=enabled)

    def status(self):
        return ("Guardian " + ("locked" if self.locked else "active")
                + " · Privacy " + ("on" if self.private else "off")
                + " · Pointer and system volume changes locked")

    def check(self, action, *, epoch=None):
        with self._lock:
            if self.locked or (epoch is not None and self.epoch != epoch):
                raise Denied("Guardian stopped this request.")
            if action in OUTPUT_LOCK:
                raise Denied("Mouse and system volume changes are locked pending safety verification.")
            if action not in READ | REVIEW | LOCAL_OPEN | VAULT | {"microphone", "playback"}:
                raise Denied("Action outside Guardian policy.")
            if self.private and action not in READ:
                raise Denied("This action is disabled in privacy mode.")

    def run(self, action, execute, *, origin=Origin.TYPED, confirm=None, description="", epoch=None):
        if not isinstance(origin, Origin) or (action in VAULT and origin is not Origin.BUTTON):
            raise Denied("Untrusted action source.")
        ticket = self.epoch if epoch is None else epoch
        self.check(action, epoch=ticket)

        def commit():
            # A pending dialog must never hold the policy lock.
            with self._lock:
                self.check(action, epoch=ticket)
                permit = _Permit(action)
                token = _NATIVE.set(permit)
                try:
                    return execute()
                finally:
                    permit.active = False
                    _NATIVE.reset(token)

        if action not in REVIEW | LOCAL_OPEN | VAULT:
            return commit()
        if confirm is None or not description.strip():
            raise Denied("Local confirmation required.")
        module = Module.GESTURES if action in {"camera", "v2"} else Module.COMPUTER
        proposal = self.gate.propose(module, description, commit)
        try:
            self.check(action, epoch=ticket)
            accepted = confirm(proposal.description) is True
            return self.gate.resolve(proposal.id, approved=accepted)
        except ApprovalRequired:
            return "Cancelled, Sir."
        finally:
            self.gate.discard(proposal.id)
