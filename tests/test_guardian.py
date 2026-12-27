"""Guardian policy tests use no real sensors, desktops, accounts or network."""
from io import BytesIO
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
import json
import os
import unittest
from unittest.mock import Mock, patch

from jarvis_omega.asset_integrity import verify_voice, verify_gesture
from jarvis_omega.core import Assistant
from jarvis_omega.desktop import Command, Desktop, website
from jarvis_omega.gesture_app import Mouse
from jarvis_omega.gesture_control import GestureProcess, gesture_command
from jarvis_omega.guardian import Denied, Guardian, Origin, require_native, secret_like
from jarvis_omega.integrations import ApprovalRequired, Module
from jarvis_omega.providers import Message, Mode, OllamaProvider, ProviderError, Reply
from jarvis_omega.storage import History, UnsafeStorage, local_state_directory
from jarvis_omega.verified_v2 import selected, verify
from jarvis_omega.voice_app import VoiceApp, safe_error
from jarvis_omega.windows_native import Windows


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.guard = Guardian()
        self.backend = Mock()
        self.desktop = Desktop(self.backend, guardian=self.guard)

    def test_untrusted_or_unknown_is_denied(self):
        for action in ("send_mail", "execute", "delete", "powershell", "trade"):
            with self.assertRaises(Denied):
                self.guard.run(action, self.backend)
        with self.assertRaises(Denied):
            self.guard.run("status", self.backend, origin="model")
        with self.assertRaises(Denied):
            self.desktop.execute(Command("open", "unknown.exe"), lambda _: True)
        self.backend.assert_not_called()

    def test_quoted_model_text_never_acts(self):
        self.assertIsNone(self.desktop.handle("A reply said open Calculator", lambda _: True))
        self.assertEqual(self.backend.mock_calls, [])

    def test_voice_open_and_folder_require_operator(self):
        for text in ("Open Calculator", "Open Downloads"):
            result = self.desktop.handle(text, lambda _: "yes", origin=Origin.SPOKEN)
            self.assertIn("Cancelled", result)
        self.assertFalse(self.backend.mock_calls)
        self.desktop.handle("Open Calculator", lambda _: True, origin=Origin.SPOKEN)
        self.backend.open_app.assert_called_once_with("calculator")

    def test_approved_site_is_exactly_the_displayed_target(self):
        approved = Mock(return_value=True)
        self.desktop.handle("Open website example.org/review?x=1", approved)
        url = self.backend.open_site.call_args.args[0]
        self.assertIn(url, approved.call_args.args[0])
        self.assertEqual(url, "https://example.org/review?x=1")

    def test_invalid_browser_authorities(self):
        for url in ("https://@example.org", "http://host.local", "https://name.localhost",
                    "https://example.org:", "https://host.internal", "https://example.org/\x7f",
                    "https://user@example.com", "https://example.org/\u202efoo"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                website(url)

    def test_credential_url_blocked_before_confirmation(self):
        confirm = Mock(return_value=True)
        self.desktop.handle("Open website example.org/?api_key=" + "sample", confirm)
        confirm.assert_not_called()
        self.assertFalse(self.backend.mock_calls)

    def test_untrusted_input_cannot_act_as_typed(self):
        self.desktop.handle("Open Notepad", lambda _: True, origin=None)
        self.assertFalse(self.backend.mock_calls)

    @patch("jarvis_omega.gesture_control.LIVE_GESTURES_ENABLED", True)
    def test_managed_preview_checks_files_before_launch_and_stops_on_lock(self):
        manager = GestureProcess(guardian=self.guard)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "gesture"
            interpreter = root / "venv" / "Scripts" / "python.exe"
            interpreter.parent.mkdir(parents=True)
            interpreter.touch()
            with patch("jarvis_omega.gesture_control.gesture_directory", return_value=root), \
                    patch("jarvis_omega.gesture_control.verify") as verify_files, \
                    patch("jarvis_omega.gesture_control.subprocess.Popen") as spawn:
                manager.handle("v2", lambda _: False)
                verify_files.assert_not_called()
                verify_files.side_effect = ValueError("Unverified copy")
                manager.handle("v2", lambda _: True)
                spawn.assert_not_called()
                verify_files.side_effect = None
                child = spawn.return_value
                child.poll.return_value = None
                child.stdin.closed = False
                manager.handle("v2", lambda _: True)
                args = spawn.call_args.args[0]
                self.assertEqual(args[:3], [str(interpreter), "-I", "-B"])
                self.assertEqual(Path(args[3]).name, "verified_v2.py")
                self.assertEqual(args[4:], ["--managed"])
                self.assertFalse(spawn.call_args.kwargs.get("shell", False))
                child.stdin.write.assert_called_once_with(b"V")
                self.guard.lockdown()
                child.stdin.close.assert_called_once()

    def test_lock_and_unlock_during_confirmation_revoke_the_request(self):
        def review(_):
            self.guard.lockdown()
            self.guard.unlock(operator_confirmed=True)
            return True
        self.desktop.handle("shutdown", review)
        self.backend.power.assert_not_called()

    def test_stale_queued_request_rejected_after_unlock(self):
        epoch = self.guard.epoch
        self.guard.lockdown()
        self.guard.unlock(operator_confirmed=True)
        self.desktop.handle("Open Calculator", lambda _: True, epoch=epoch)
        self.backend.open_app.assert_not_called()

    def test_policy_transition_revokes_future_adapter_requests(self):
        item = self.guard.gate.propose(Module.GMAIL, "Fake request", self.backend)
        self.guard.privacy(True)
        with self.assertRaises(ApprovalRequired):
            self.guard.gate.resolve(item.id, approved=True)
        self.backend.assert_not_called()

    def test_failing_approval_ui_cannot_leave_executable_pending(self):
        with self.assertRaises(RuntimeError):
            self.guard.run("restart", self.backend, description="Restart?", confirm=Mock(side_effect=RuntimeError()))
        self.assertFalse(self.guard.gate._pending)
        self.backend.assert_not_called()

    def test_local_decision_required_to_unlock(self):
        self.guard.lockdown()
        for value in (False, 1, "yes"):
            with self.assertRaises(Denied):
                self.guard.unlock(operator_confirmed=value)
        self.assertTrue(self.guard.locked)
        self.guard.unlock(operator_confirmed=True)
        self.guard.privacy(True)
        with self.assertRaises(Denied):
            self.guard.privacy(False)
        self.assertTrue(self.guard.private)

    def test_failure_of_one_shutdown_handler_does_not_skip_next(self):
        released = Mock()
        self.guard.on_stop(Mock(side_effect=OSError()))
        self.guard.on_stop(released)
        with self.assertRaises(Denied):
            self.guard.lockdown()
        released.assert_called_once()
        self.assertTrue(self.guard.locked)

    def test_lockdown_blocks_even_read_only_commands_and_releases_child(self):
        gestures = GestureProcess(guardian=self.guard)
        proc = gestures.process = Mock()
        proc.poll.return_value = None
        proc.stdin.closed = False
        self.guard.lockdown()
        proc.stdin.close.assert_called_once()
        for prompt in ("battery", "open notepad", "screenshot", "restart"):
            self.desktop.handle(prompt, lambda _: True)
        self.assertFalse(self.backend.mock_calls)

    @patch("jarvis_omega.gesture_control.LIVE_GESTURES_ENABLED", True)
    def test_camera_confirmation_and_private_denial(self):
        self.assertEqual(gesture_command("Open V2 preview"), "v2")
        gestures = GestureProcess(guardian=self.guard)
        with patch.object(gestures, "_launch") as launch:
            gestures.handle("v2", lambda _: False)
            gestures.handle("preview")
            self.guard.privacy(True)
            gestures.handle("v2", lambda _: True)
            launch.assert_not_called()
            self.guard.privacy(False, operator_confirmed=True)
            gestures.handle("v2", lambda _: True)
            launch.assert_called_once_with(True)

    def test_direct_windows_outputs_are_locked(self):
        native = Windows.__new__(Windows)
        for fn, args in ((native.screenshot, ()), (native.power, ("restart",)),
                         (native.open_app, ("notepad",)), (native.open_site, ("https://example.org",)),
                         (native.volume, ("mute", "")), (native.volume, ("volume_set", 20))):
            with self.assertRaises(Denied):
                fn(*args)
        mouse = Mouse.__new__(Mouse)
        for op, args in (("move", (.4, .6)), ("move_now", (.1, .1)), ("click", ("left",)),
                         ("scroll", (1,)), ("left_down", ()), ("left_up", ()), ("volume", (5,))):
            with self.assertRaises(Denied):
                getattr(mouse, op)(*args)

    def test_permit_is_scoped_and_expires_even_after_an_error(self):
        def action():
            require_native("open")
            with self.assertRaises(Denied):
                require_native("screenshot")
            raise RuntimeError
        with self.assertRaises(RuntimeError):
            self.guard.run("open", action, description="Open test fixture?", confirm=lambda _: True)
        with self.assertRaises(Denied):
            require_native("open")


class PrivacyTests(unittest.TestCase):
    def setUp(self):
        self.history = History()
        self.addCleanup(self.history.close)
        self.guard = Guardian()
        self.model = Mock()
        self.model.respond.return_value = Reply("Hello, Sir.", 0, 1, 0, 2, 2)
        self.app = Assistant(self.model, self.history, guardian=self.guard)

    def test_private_conversation_has_no_read_or_write_through(self):
        self.history.add("earlier", "history")
        saved = self.history.recent()
        self.guard.privacy(True)
        self.app.converse("new")
        self.assertEqual(self.history.recent(), saved)
        self.assertEqual([m.role for m in self.model.respond.call_args.args[0]], ["system", "user"])
        for action in ("camera", "v2", "site", "microphone", "playback", "screenshot", "folder", "open",
                       "restart", "shutdown", "close", "clear"):
            with self.assertRaises(Denied):
                self.guard.check(action)

    def test_midstream_lockdown_drops_pending_text_and_storage(self):
        seen = []
        def interrupted(*args, on_sentence):
            self.guard.lockdown()
            on_sentence("A stale response.")
        self.model.respond.side_effect = interrupted
        with self.assertRaises(Denied):
            self.app.converse("safe prompt", on_sentence=seen.append)
        self.assertEqual(seen, [])
        self.assertFalse(self.history.recent())

    def test_does_not_send_obvious_secrets_or_old_sensitive_context(self):
        fake = "password: " + "sample"
        self.assertTrue(secret_like(fake))
        with self.assertRaises(ValueError):
            self.app.converse(fake)
        self.model.respond.assert_not_called()
        self.history.add(fake, "earlier")
        self.app.converse("How does a password manager work?")
        self.assertNotIn(fake, repr(self.model.respond.call_args))

    def test_secret_in_link_is_rejected_in_chat_and_private_mode(self):
        for private in (False, True):
            if private:
                self.guard.privacy(True)
            for link in ("https://example.org/?token=sample", "https://user:sample@example.org"):
                with self.assertRaises(ValueError):
                    self.app.converse("Can you review " + link)
        self.model.respond.assert_not_called()
        self.assertFalse(self.history.recent())

    def test_privacy_exit_does_not_add_private_turn_to_future_context(self):
        self.history.add("public", "public response")
        self.guard.privacy(True)
        self.app.converse("private request")
        self.guard.privacy(False, operator_confirmed=True)
        self.app.converse("standard request")
        messages = self.model.respond.call_args.args[0]
        self.assertIn("public", [m.content for m in messages])
        self.assertNotIn("private request", [m.content for m in messages])

    def test_secret_like_output_not_stored_or_streamed(self):
        seen = []
        def reply(*args, on_sentence):
            text = "API key: " + "sample"
            on_sentence(text)
            return Reply(text, 0, 1, 0, 1, 1)
        self.model.respond.side_effect = reply
        with self.assertRaises(ProviderError):
            self.app.converse("safe prompt", on_sentence=seen.append)
        self.assertFalse(seen)
        self.assertFalse(self.history.recent())

    def test_local_only_provider_and_model(self):
        for field, value in (("base_url", "https://example.org"), ("model", "cloud")):
            provider = OllamaProvider()
            provider._opener = Mock()
            setattr(provider, field, value)
            with self.assertRaises(ProviderError):
                provider.warm()
            with self.assertRaises(ProviderError):
                provider.respond([Message("user", "test")], Mode.DEEP)
            provider._opener.open.assert_not_called()

    def test_unsafe_control_sequence_in_fast_response_is_refused(self):
        provider = OllamaProvider()
        provider._opener = Mock()
        payload = {"message": {"content": json.dumps({"answer": "Sir, \x1btest."})},
                   "done": True, "done_reason": "stop"}
        provider._opener.open.return_value = BytesIO(json.dumps(payload).encode())
        with self.assertRaises(ProviderError):
            provider.respond([Message("system", "neutral")], Mode.FAST)

    def test_oversized_model_line_is_rejected_before_parsing(self):
        provider = OllamaProvider()
        provider._opener = Mock()
        provider._opener.open.return_value = BytesIO(b" " * 70000)
        with self.assertRaisesRegex(ProviderError, "budget"):
            provider.respond([Message("system", "neutral")], Mode.FAST)

    def test_unexpected_exception_text_stays_out_of_transcript(self):
        self.assertNotIn("private text", safe_error(RuntimeError("private text")))
        self.assertNotIn("sample", safe_error(ProviderError("password=" + "sample")))

    def test_storage_rejects_relative_or_linked_files(self):
        with patch.dict(os.environ, {"LOCALAPPDATA": "relative"}), self.assertRaises(UnsafeStorage):
            local_state_directory()
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"LOCALAPPDATA": directory}):
            root = local_state_directory()
            root.mkdir()
            file = root / "test"
            file.write_bytes(b"fixture")
            try:
                os.link(file, root / "events.log")
            except PermissionError:
                # AppContainer blocks hard-link creation. Exercise the same metadata check.
                log = root / "events.log"
                log.touch()
                original = Path.lstat
                def linked(path):
                    info = original(path)
                    return Mock(st_mode=info.st_mode, st_nlink=2, st_file_attributes=0) if path == log else info
                with patch.object(Path, "lstat", linked), self.assertRaises(UnsafeStorage):
                    local_state_directory()
                return
            with self.assertRaises(UnsafeStorage):
                local_state_directory()

    def test_tampered_runtime_and_voice_files_are_rejected(self):
        with self.assertRaises(ValueError):
            selected(b"unapproved")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "FILES.sha256").write_bytes(b"unapproved")
            with self.assertRaises(ValueError):
                verify(root)
            path = root / "base-tokens.txt"
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_voice(path, path.name)
            model = root / "hand_landmarker.task"
            model.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_gesture(model)

    def test_voice_lockdown_cancels_pending_and_cannot_be_undone_by_speech(self):
        ui = VoiceApp.__new__(VoiceApp)
        ui.guardian = self.guard
        ui.events, ui.jobs = Queue(), Queue()
        ui.stop_audio, ui.cancel_capture, ui.release = Event(), Event(), Event()
        ui.pending, ui.notice, ui.dialog_cancel = Mock(), "old", Mock()
        cancel = ui.dialog_cancel
        for field in ("muted", "wake", "text_only", "transcript", "entry", "unlock_button", "status"):
            setattr(ui, field, Mock())
        ui.job = None
        ui.lockdown()
        self.assertTrue(ui.stop_audio.is_set() and ui.cancel_capture.is_set())
        self.assertIsNone(ui.pending)
        ui.wake.set.assert_called_with(False)
        cancel.assert_called_once()
        self.assertFalse(ui.record())
        self.assertFalse(ui.submit("wake", Mock()))
        self.assertTrue(self.guard.locked)
