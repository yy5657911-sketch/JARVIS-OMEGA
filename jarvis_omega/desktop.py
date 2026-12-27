"""Literal user-command routing. Model responses cannot call this module."""

from dataclasses import dataclass
from datetime import datetime
import re
from urllib.parse import urlsplit

from .guardian import Denied, Guardian, Origin, secret_like
from .content_policy import command_text


APPS = {
    "calculator": "Calculator", "notepad": "Notepad", "chrome": "Chrome",
    "edge": "Edge", "firefox": "Firefox", "paint": "Paint",
    "file explorer": "File Explorer", "visual studio code": "Visual Studio Code",
}
ALIASES = {"calc": "calculator", "google chrome": "chrome", "microsoft edge": "edge",
           "explorer": "file explorer", "vs code": "visual studio code"}
FOLDERS = {"home", "desktop", "documents", "downloads", "pictures", "project", "screenshots"}
SITES = {"google": "https://www.google.com", "youtube": "https://www.youtube.com",
         "wikipedia": "https://www.wikipedia.org", "github": "https://github.com"}


@dataclass(frozen=True)
class Command:
    action: str
    argument: str | int = ""


def website(value: str) -> str:
    if secret_like(value):
        raise ValueError("Guardian blocked possible credentials in the address.")
    if re.fullmatch(r"[a-z0-9-]+(?: dot [a-z0-9-]+)+[.!?]?", value, re.I):
        value = re.sub(r" dot ", ".", value.rstrip(".!?"), flags=re.I)
    if re.fullmatch(r"(?:https?://)?(?:[a-z\d-]+\.)+[a-z]{2,}\.", value, re.I):
        value = value[:-1]
    value = SITES.get(value.lower(), value)
    if len(value) > 2048 or not value.isascii() or "@" in value.split("://")[-1].split("/")[0]:
        raise ValueError("Use a short, unambiguous ASCII website address without credentials.")
    if any(character.isspace() or ord(character) < 32 or ord(character) == 127 or character in '\\<>"`' for character in value):
        raise ValueError("Enter a website address without spaces or special delimiters.")
    url = value if "://" in value else f"https://{value}"
    parts = urlsplit(url)
    host = parts.hostname or ""
    if (parts.netloc.lower() != host or host.endswith((".local", ".localhost", ".internal", ".lan", ".home.arpa"))
            or parts.scheme not in {"http", "https"} or parts.username or parts.password
            or parts.port is not None or not re.fullmatch(
                r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", host, re.I)):
        raise ValueError("Use a public HTTP or HTTPS website address, such as example.com.")
    return url


def parse_command(text: str) -> Command | None:
    text = re.sub(r"^\s*(?:please\s+|(?:hey\s+)?jarvis[,\s]+)", "", text.strip(), flags=re.I)
    plain = text.rstrip(".?!").strip().lower()
    if plain in {"windows commands", "computer commands", "/windows"}:
        return Command("help")
    for action, phrases in {
        "time": {"time", "current time", "what time is it", "what is the time", "tell me the time"},
        "date": {"date", "today's date", "what is the date", "what's today's date", "tell me the date"},
        "battery": {"battery", "battery percentage", "battery status", "what is my battery percentage"},
        "status": {"system status", "computer status"},
        "volume": {"volume", "system volume", "what is the volume"},
        "mute": {"mute", "mute sound", "mute system", "mute volume"},
        "unmute": {"unmute", "unmute sound", "unmute system", "unmute volume"},
        "screenshot": {"take a screenshot", "take screenshot", "screenshot", "capture screen"},
        "shutdown": {"shutdown", "shut down", "shut down the computer", "shutdown windows"},
        "restart": {"restart", "restart the computer", "restart windows", "reboot"},
    }.items():
        if plain in phrases:
            return Command(action)
    if re.match(r"^(?:delete|remove|erase)\s+", plain):
        return Command("disabled_delete")
    if plain in {"volume up", "turn up the volume", "increase volume", "increase the volume"}:
        return Command("volume_delta", 10)
    if plain in {"volume down", "turn down the volume", "decrease volume", "decrease the volume"}:
        return Command("volume_delta", -10)
    match = re.fullmatch(r"(?:set (?:the |system )?volume(?: to)?|volume) "
                         r"(-?\d{1,4}|[a-z -]+?)(?: ?%| percent)?", plain)
    if match:
        level = match[1]
        if level.lstrip("-").isdigit():
            return Command("volume_set", int(level))
        from .phonemes import number_words

        for number in range(101):
            if level.replace("-", " ") == number_words(str(number)):
                return Command("volume_set", number)
        return Command("unsupported")
    match = re.fullmatch(r"(open|launch|close) (.+)", text, re.I)
    if not match:
        return None
    verb, original = match.groups()
    target = original.strip().rstrip(".?!").lower()
    app = ALIASES.get(target, target)
    if app in APPS:
        return Command("close" if verb.lower() == "close" else "open", app)
    if verb.lower() == "close":
        return Command("unsupported")
    if target.startswith("folder ") or target.endswith(" folder"):
        folder = target.removeprefix("folder ").removesuffix(" folder").removeprefix("my ")
        return Command("folder", folder) if folder in FOLDERS else Command("unsupported")
    if target.removeprefix("my ") in FOLDERS:
        return Command("folder", target.removeprefix("my "))
    if target.startswith(("website ", "site ")):
        return Command("site", original.partition(" ")[2].strip())
    if target in SITES or re.match(r"(?i)^(?:https?://|[a-z0-9-]+\.[a-z]{2,}(?:[/?#]|$))", original):
        return Command("site", original)
    return Command("unsupported")


class Desktop:
    def __init__(self, backend=None, gate=None, *, guardian=None):
        self.backend = backend
        self.guardian = guardian or Guardian(gate)
        self.gate = self.guardian.gate

    def handle(self, text, confirm, *, origin=Origin.TYPED, epoch=None):
        try:
            if not command_text(text):
                return None
            if len(text) > 2300:
                raise ValueError("Please shorten that request.")
            command = parse_command(text)
            if command is None:
                return None
            return self.execute(command, confirm, origin=origin, epoch=epoch)
        except (OSError, ValueError, RuntimeError) as error:
            return f"Sir, {error}"

    def execute(self, command, confirm, *, origin=Origin.TYPED, epoch=None):
        if not isinstance(origin, Origin):
            raise Denied("Untrusted action source.")
        action, value = command.action, command.argument
        if action == "disabled_delete":
            return "Sir, file deletion is unavailable in JARVIS."
        if action == "unsupported":
            return "Sir, that target is outside the Windows command allowlist. Say Windows commands for examples."
        if action == "volume_set" and (type(value) is not int or not 0 <= value <= 100):
            raise ValueError("Volume must be between 0 and 100 percent.")
        if ((action in {"open", "close"} and value not in APPS)
                or (action == "folder" and value not in FOLDERS)):
            raise Denied("Target outside the Windows allowlist.")
        if action not in {"open", "close", "folder", "site", "time", "date", "help", "screenshot",
                          "shutdown", "restart", "battery", "status", "volume", "volume_set",
                          "volume_delta", "mute", "unmute"}:
            raise Denied("Unsupported Windows action.")
        guard = self.guardian
        ticket = guard.epoch if epoch is None else epoch
        guard.check(action, epoch=ticket)
        if action == "time":
            return f"Sir, it is {datetime.now().astimezone():%I:%M %p}."
        if action == "date":
            return f"Sir, today is {datetime.now().astimezone():%A, %d %B %Y}."
        if action == "help":
            return ("Sir, try Open Calculator, Open website example.com, Open Downloads, "
                    "System volume, Battery percentage, or Take a screenshot.")

        def run(fn, description=""):
            return guard.run(action, fn, description=description, origin=origin,
                             confirm=confirm, epoch=ticket)

        if action == "site":
            url = website(value)
        if self.backend is None:
            from .windows_native import Windows
            self.backend = Windows()
        backend = self.backend
        if action == "open":
            run_result = run(lambda: backend.open_app(value), f"Open {APPS[value]}?")
            return run_result if isinstance(run_result, str) else f"Opening {APPS[value]}, Sir."
        if action == "close":
            windows = frozenset(backend.app_windows(value))
            if not windows:
                return f"Sir, no open {APPS[value]} windows were found."
            return run(lambda: backend.close_app(value, windows),
                       f"Request closing {len(windows)} {APPS[value]} window(s)? Save any unsaved work first.")
        if action == "folder":
            result = run(lambda: backend.open_folder(value), f"Open the {value} folder?")
            return result if isinstance(result, str) else f"Opening {value}, Sir."
        if action == "site":
            result = run(lambda: backend.open_site(url), f"Open this address in your browser?\n{url}")
            return result if isinstance(result, str) else f"Opening {urlsplit(url).hostname}, Sir."
        if action == "volume":
            level, muted = run(lambda: backend.volume(action, value))
            return f"Sir, system volume is {level} percent" + (" and muted." if muted else ".")
        if action in {"battery", "status"}:
            return run(lambda: backend.status(action == "battery"))
        if action == "screenshot":
            return run(lambda: f"Screenshot saved, Sir. {backend.screenshot()}",
                       "Capture the primary display and save it in the local Screenshots folder?")
        if action in {"shutdown", "restart"}:
            return run(lambda: backend.power(action),
                       f"{action.capitalize()} Windows now? Save your work before confirming.")
        raise Denied("Unsupported Windows action.")
