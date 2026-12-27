from dataclasses import dataclass
from enum import Enum
from threading import Lock
from time import monotonic
from typing import Callable, Protocol
from uuid import uuid4


class Module(Enum):
    VOICE = "voice"
    WAKE_WORD = "wake_word"
    GESTURES = "gestures"
    COMPUTER = "computer_control"
    DASHBOARD = "dashboard"
    GMAIL = "gmail"
    TRADING = "trading_analysis"
    SMART_HOME = "smart_home"


@dataclass(frozen=True)
class InputEvent:
    source: Module
    text: str


class InputHandler(Protocol):
    def __call__(self, event: InputEvent) -> None: ...


class OutputChannel(Protocol):
    def publish(self, text: str) -> None: ...


@dataclass(frozen=True)
class Proposal:
    id: str
    module: Module
    description: str


class ApprovalRequired(PermissionError):
    pass


class ApprovalGate:
    """For trusted adapters and operator UI only. Model text cannot call this gate."""

    def __init__(self, clock: Callable[[], float] = monotonic):
        self._clock = clock
        self._lock = Lock()
        self._pending: dict[str, tuple[Callable[[], object], float]] = {}

    def propose(self, module: Module, description: str, execute: Callable[[], object]) -> Proposal:
        if not description.strip():
            raise ValueError("Approval requires an action description.")
        proposal = Proposal(uuid4().hex, module, description)
        with self._lock:
            now = self._clock()
            self._pending = {key: entry for key, entry in self._pending.items() if entry[1] > now}
            self._pending[proposal.id] = (execute, now + 120)
        return proposal

    def resolve(self, proposal_id: str, *, approved: bool) -> object:
        if type(approved) is not bool:
            raise TypeError("Approval must be an explicit operator decision.")
        with self._lock:
            pending = self._pending.pop(proposal_id, None)
        if not approved or pending is None or pending[1] <= self._clock():
            raise ApprovalRequired("Action declined, expired, unknown, or already used.")
        return pending[0]()

    def discard(self, proposal_id: str) -> None:
        with self._lock:
            self._pending.pop(proposal_id, None)

    def revoke_all(self) -> None:
        with self._lock:
            self._pending.clear()
