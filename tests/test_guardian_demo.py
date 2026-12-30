import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from jarvis_omega import guardian_demo
from jarvis_omega.guardian import Denied, Guardian


class GuardianDemoTests(unittest.TestCase):
    def test_six_scenarios(self):
        rows = list(guardian_demo.scenarios())
        self.assertEqual(len(rows), 6)
        for label, actual, expected in rows:
            with self.subTest(label=label):
                self.assertEqual(actual, expected)

    def test_mismatch_returns_failure(self):
        with patch.object(guardian_demo, "scenarios", return_value=[
                ("Example", "ran", "blocked")]), redirect_stdout(StringIO()) as out:
            self.assertEqual(guardian_demo.main(), 1)
            self.assertIn("FAIL", out.getvalue())

    def test_lockdown_during_confirmation_cancels_pending_action(self):
        guardian = Guardian()
        events = []

        def confirm(_):
            events.append("prompt")
            guardian.lockdown()
            return True

        try:
            guardian.run("screenshot", lambda: events.append("ran"),
                         confirm=confirm, description="Simulated screenshot")
        except Denied:
            pass
        self.assertEqual(events, ["prompt"])
        self.assertTrue(guardian.locked)
