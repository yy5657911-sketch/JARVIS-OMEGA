from io import BytesIO
import json
import unittest
from unittest.mock import Mock

from jarvis_omega.core import Assistant
from jarvis_omega.providers import Message, Mode, OllamaProvider, Reply, answer_prefix
from jarvis_omega.storage import History
from jarvis_omega.voice import SpeechGate, wake_command


class LiveVoiceTests(unittest.TestCase):
    def test_streams_sentence_before_terminal_metadata_and_ignores_thinking(self):
        provider = OllamaProvider()
        seen = []
        events = [
            {"message": {"thinking": "Ignore this.", "content": '{"answer":"Sir. '}},
            {"message": {"content": "Venus is a planet. "}},
            {"message": {"content": 'Mars is another."}'}},
            {"done": True, "done_reason": "stop"},
        ]

        class Stream(BytesIO):
            def readline(self, limit=-1):
                if not events:
                    return b""
                event = events.pop(0)
                if event.get("done"):
                    assert seen == ["Sir. Venus is a planet."]
                return json.dumps(event).encode()

        provider._opener = Mock()
        provider._opener.open.return_value = Stream()
        reply = provider.respond([Message("system", "Help.")], Mode.FAST, on_sentence=seen.append)
        self.assertEqual(seen, ["Sir. Venus is a planet.", "Mars is another."])
        self.assertIn("Mars", reply.text)
        self.assertIs(json.loads(provider._opener.open.call_args.args[0].data)["think"], False)

    def test_partial_json_waits_for_unicode_escape(self):
        self.assertEqual(answer_prefix(r'{"answer":"Sir, \ud83d'), "Sir, ")
        self.assertEqual(answer_prefix(r'{"answer":"Sir, \ud83d\ude00"}'), "Sir, 😀")

    def test_retries_title_only_without_saving_it(self):
        history = History()
        self.addCleanup(history.close)
        provider = Mock()
        provider.respond.side_effect = [
            Reply("Sir.", 0, 0, 0, 1, 1),
            Reply("42.", 0, 0, 0, 1, 1),
        ]
        reply = Assistant(provider, history).converse("Six times seven?")
        self.assertEqual(reply.text, "Sir, 42.")
        self.assertEqual(provider.respond.call_count, 2)
        self.assertEqual(len(history.recent()), 2)

    def test_wake_prefix_and_silence_endpoint(self):
        self.assertEqual(wake_command("Hey, Jarvis. What time is it?"), "What time is it?")
        self.assertEqual(wake_command("Hey Jarvis."), "")
        self.assertIsNone(wake_command("She said hey Jarvis."))
        gate = SpeechGate()
        for _ in range(100):
            self.assertFalse(gate.feed(.001))
        self.assertFalse(gate.started)
        for _ in range(3):
            self.assertFalse(gate.feed(.02))
        self.assertTrue(gate.started)
        self.assertFalse(any(gate.feed(.001) for _ in range(23)))
        self.assertTrue(gate.feed(.001))
