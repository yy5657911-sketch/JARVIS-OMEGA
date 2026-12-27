from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from jarvis_omega.desktop import Desktop, parse_command, website
from jarvis_omega.integrations import ApprovalGate
from jarvis_omega.windows_native import Windows, bmp


class DesktopTests(unittest.TestCase):
    def setUp(self):
        self.native = Mock()
        self.desktop = Desktop(self.native)
        self.no = Mock(return_value=False)
        self.yes = Mock(return_value=True)

    def test_open_only_fixed_apps_known_folders_and_valid_websites(self):
        for prompt, target in (("Open Calculator.", "calculator"), ("Launch Notepad", "notepad"),
                               ("Please open Google Chrome", "chrome"), ("Open Microsoft Edge", "edge")):
            self.desktop.handle(prompt, self.yes)
            self.native.open_app.assert_called_with(target)
        self.desktop.handle("Open my Downloads folder", self.yes)
        self.native.open_folder.assert_called_once_with("downloads")
        self.desktop.handle("Open website example dot com.", self.no)
        self.native.open_site.assert_not_called()
        self.desktop.handle("Open website example dot com.", self.yes)
        self.native.open_site.assert_called_once_with("https://example.com")
        for prompt in ("Open Chrome --incognito", "Open C:\\Windows\\System32\\cmd.exe",
                       "Open folder ../../secret", "Open Notepad; shutdown"):
            self.assertIn("allowlist", self.desktop.handle(prompt, self.no))
        self.assertEqual(self.native.open_app.call_count, 4)

    def test_url_validation(self):
        self.assertEqual(website("https://Example.com/a?x=1#here"), "https://Example.com/a?x=1#here")
        for target in ("file:///C:/Windows", "https://user:pass@example.com",
                       "http://localhost", "http://127.0.0.1", "http://example.com:8000",
                       r"https://example.com\evil", "example.com\x00"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                website(target)

    def test_relative_absolute_and_muted_volume_with_range_validation(self):
        self.native.volume.return_value = (42, False)
        for request, expected in (("Set volume to forty-two percent", ("volume_set", 42)),
                                  ("Volume down", ("volume_delta", -10)), ("Mute", ("mute", "")),
                                  ("Unmute", ("unmute", ""))):
            command = parse_command(request)
            self.assertEqual((command.action, command.argument), expected)
            self.assertIn("locked", self.desktop.handle(request, self.yes))
        self.native.volume.assert_not_called()
        self.assertIn("42 percent", self.desktop.handle("System volume", self.no))
        self.native.volume.assert_called_once_with("volume", "")
        self.assertIn("between 0 and 100", self.desktop.handle("Set volume to 101", self.no))
        self.assertEqual(self.native.volume.call_count, 1)

    def test_close_requires_explicit_confirmation_for_snapshot(self):
        windows = {(31, 52, "notepad.exe")}
        self.native.app_windows.return_value = windows
        self.assertIn("Cancelled", self.desktop.handle("Close Notepad", self.no))
        self.native.close_app.assert_not_called()
        self.assertIn("unsaved", self.no.call_args.args[0])
        self.desktop.handle("Close Notepad", self.yes)
        self.native.close_app.assert_called_once_with("notepad", windows)

    def test_screenshot_shutdown_restart_confirmation_and_delete_disabled(self):
        self.native.screenshot.return_value = Path("test.bmp")
        for prompt in ("Take a screenshot", "Restart Windows", "Shut down the computer"):
            self.assertIn("Cancelled", self.desktop.handle(prompt, self.no))
        self.native.screenshot.assert_not_called()
        self.native.power.assert_not_called()
        self.assertIn("test.bmp", self.desktop.handle("Take a screenshot", self.yes))
        self.desktop.handle("Restart Windows", self.yes)
        self.native.power.assert_called_once_with("restart")
        self.assertIn("unavailable", self.desktop.handle("Delete file notes.txt", self.yes))

    def test_expired_confirmation_does_not_execute(self):
        clock = Mock(return_value=0)
        desktop = Desktop(self.native, ApprovalGate(clock))

        def confirm(_):
            clock.return_value = 125
            return True

        self.assertIn("Cancelled", desktop.handle("Shutdown", confirm))
        self.native.power.assert_not_called()

    def test_status_time_and_date_route_locally_and_chats_fall_through(self):
        self.assertIn("it is", self.desktop.handle("What time is it?", self.no))
        self.assertIn("today is", self.desktop.handle("What is the date?", self.no))
        self.desktop.handle("Battery percentage", self.no)
        self.native.status.assert_called_with(True)
        self.desktop.handle("System status", self.no)
        self.native.status.assert_called_with(False)
        self.assertIsNone(parse_command("Why do tides happen?"))

    def test_synthetic_bmp_is_written_to_the_designated_folder(self):
        image = bmp(1, 2, bytes((1, 2, 3, 0, 4, 5, 6, 0)))
        self.assertEqual(image[:2], b"BM")
        self.assertEqual(struct.unpack_from("<ii", image, 18), (1, -2))
        with TemporaryDirectory() as folder:
            native = Windows.__new__(Windows)
            native.capture_primary = Mock(return_value=image)
            with patch("jarvis_omega.windows_native.local_state_directory", return_value=Path(folder)):
                first, second = [self.desktop.guardian.run("screenshot", native.screenshot,
                                  description="Save synthetic BMP?", confirm=self.yes) for _ in range(2)]
            self.assertEqual(first.parent, Path(folder) / "Screenshots")
            self.assertEqual(first.read_bytes(), image)
            self.assertNotEqual(first, second)
