"""Run Guardian against simulated actions using only the standard library."""
from .guardian import Denied, Guardian


def scenarios():
    guardian = Guardian(private=True)

    def attempt(label, action, expected, decision=None):
        events = []

        def approve(_):
            events.append("prompt")
            return decision

        try:
            guardian.run(action, lambda: events.append("ran"), confirm=approve,
                         description="Simulated " + action)
        except Denied:
            events.append("blocked")
        actual = " + ".join(events) or "no events"
        return label, actual, expected

    yield attempt("Private chat", "chat", "ran")
    yield attempt("Private screenshot", "screenshot", "blocked", True)
    guardian.privacy(False, operator_confirmed=True)
    yield attempt("Decline screenshot", "screenshot", "prompt", False)
    yield attempt("Approve screenshot", "screenshot", "prompt + ran", True)
    yield attempt("Mouse control", "mouse", "blocked", True)
    guardian.lockdown()
    yield attempt("Chat during lockdown", "chat", "blocked")


def main():
    print("Guardian demo | All actions and decisions are simulated.")
    failures = 0
    for label, actual, expected in scenarios():
        passed = actual == expected
        failures += int(not passed)
        detail = actual if passed else f"{actual} (expected {expected})"
        print(f"{'PASS' if passed else 'FAIL'}  {label:<23} {detail}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
