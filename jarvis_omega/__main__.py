import argparse
import secrets
import sqlite3
import sys

from .core import Assistant, DEFAULT_PERSONALITY
from .desktop import Desktop
from .guardian import Guardian, Denied, Origin, secret_like
from .gesture_control import gesture_command, GestureProcess
from .providers import Mode, ProviderError, create_provider
from .storage import History, UnsafeStorage, configure_logging, local_state_directory
from .windows_protection import ProtectionError


def local_confirmation(prompt, word="CONFIRM"):
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return False
    challenge = f"{word} {secrets.randbelow(1_000_000):06d}"
    return input(f"{prompt} Type {challenge}: ") == challenge


def main() -> int:
    parser = argparse.ArgumentParser(description="JARVIS OMEGA local text assistant")
    parser.add_argument("--ephemeral", action="store_true", help="Keep this session in memory only.")
    parser.add_argument("--private", action="store_true", help="Text only, no history, local model only.")
    parser.add_argument("--mode", choices=[mode.value for mode in Mode], default="fast")
    parser.add_argument("--personality", default="", help="Additional instructions about tone.")
    args = parser.parse_args()
    if len(args.personality.encode()) > 400:
        parser.error("--personality exceeds 400 UTF-8 bytes")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        directory = None if args.ephemeral or args.private else local_state_directory()
        if directory:
            directory.mkdir(parents=True, exist_ok=True)
            local_state_directory()
        configure_logging(directory)
        history = History(directory / "history.sqlite" if directory else ":memory:")
    except (OSError, sqlite3.Error, UnsafeStorage, ProtectionError) as error:
        print(f"JARVIS OMEGA: Could not open local state ({error}). Try --ephemeral.",
              file=sys.stderr)
        return 1

    guard = Guardian(private=args.private)
    assistant = Assistant(create_provider(), history, DEFAULT_PERSONALITY + " " + args.personality, guardian=guard)
    desktop = Desktop(guardian=guard)
    gestures = GestureProcess(guardian=guard)
    mode = Mode(args.mode)
    print("At your service, Sir. /fast  /deep  /clear  /windows  /guardian  /privacy  /lockdown  /quit")
    print(guard.status())

    confirm = local_confirmation

    def lock():
        guard.lockdown()
        print("Guardian locked. Type /unlock for local confirmation.")
    try:
        while True:
            try:
                text = input(f"You [{mode.value}]> ").strip()
            except KeyboardInterrupt:
                lock()
                continue
            except EOFError:
                print()
                return 0
            if text == "/quit":
                return 0
            if text in {"/fast", "/deep"}:
                mode = Mode(text[1:])
                continue
            if not text:
                continue
            try:
                if text.lower() in {"/lockdown", "emergency lockdown", "guardian lockdown"}:
                    lock()
                    continue
                if text == "/guardian":
                    print(guard.status())
                    continue
                if text == "/unlock":
                    guard.unlock(operator_confirmed=confirm("Unlock this session?", "UNLOCK"))
                    print(guard.status())
                    continue
                if guard.locked:
                    print("Guardian locked. Use /unlock or /quit.")
                    continue
                if text in {"/privacy", "/privacy on", "/privacy off"}:
                    enabled = text != "/privacy off"
                    guard.privacy(enabled, operator_confirmed=enabled or confirm("Leave privacy mode?"))
                    print(guard.status())
                    continue
                if secret_like(text):
                    print("Guardian blocked possible credentials.")
                    continue
                if text == "/clear":
                    if guard.private:
                        print("History is disabled in privacy mode.")
                        continue
                    result = guard.run("clear", history.clear, description="Clear local conversation history?",
                                       confirm=lambda p: confirm(p, "CLEAR"))
                    print(result or "Conversation cleared, Sir.")
                    continue
                gesture = gesture_command(text)
                # Piped text cannot inherit the authority of a local operator.
                source = Origin.TYPED if sys.stdin.isatty() else None
                result = (gestures.handle(gesture, confirm, origin=source) if gesture
                          else desktop.handle(text, confirm, origin=source))
                if result is not None:
                    print(f"JARVIS> {result}")
                    continue
                if text.startswith("/") and " " not in text:
                    print("Commands include /fast, /deep, /clear, /windows, /guardian, /privacy, /lockdown, /unlock, /quit")
                    continue
                reply = assistant.converse(text, mode).text
                print("JARVIS> " + "\n       | ".join(reply.splitlines()))
            except (ProviderError, ValueError, Denied) as error:
                print(f"JARVIS> {error}", file=sys.stderr)
            except sqlite3.Error:
                print("JARVIS> Local conversation storage failed.", file=sys.stderr)
            except EOFError:
                return 0
            except KeyboardInterrupt:
                lock()
    finally:
        gestures.stop(closing=True)
        history.close()


if __name__ == "__main__":
    raise SystemExit(main())
