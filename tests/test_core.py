from io import BytesIO
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from jarvis_omega.core import Assistant
from jarvis_omega.integrations import ApprovalGate, ApprovalRequired, Module
from jarvis_omega.providers import Message, Mode, OllamaProvider, ProviderError, Reply, create_provider
from jarvis_omega.storage import History, UnsafeStorage, configure_logging, local_state_directory


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.history = History()
        self.addCleanup(self.history.close)
        self.provider = Mock()
        self.provider.respond.return_value = Reply("Certainly, Sir.", 0.1, 1, 0, 20, 20)
        self.assistant = Assistant(self.provider, self.history, "Address me as Sir")

    def test_history_personality_and_mode_are_passed_to_provider(self):
        self.assistant.converse("नमस्ते")
        self.assistant.converse("Hello again", Mode.DEEP)
        messages, mode = self.provider.respond.call_args.args
        self.assertEqual(mode, Mode.DEEP)
        self.assertEqual(messages, [
            Message("system", "Address me as Sir"), Message("user", "नमस्ते"),
            Message("assistant", "Certainly, Sir."), Message("user", "Hello again"),
        ])

    def test_invalid_input_does_not_call_provider(self):
        for text in ("  ", "अ" * 600):
            with self.assertRaises(ValueError):
                self.assistant.converse(text)
        self.provider.respond.assert_not_called()

    def test_literal_address_is_preserved_in_hindi(self):
        self.provider.respond.return_value = Reply("सर, उत्तर ४२ है।", 0, 1, 0, 20, 20)
        self.assertEqual(self.assistant.converse("छह गुणा सात").text, "Sir, उत्तर ४२ है।")

    def test_provider_failure_does_not_write_history(self):
        self.provider.respond.side_effect = ProviderError("unavailable")
        with self.assertLogs("jarvis_omega.core", level=logging.WARNING) as logs:
            with self.assertRaises(ProviderError):
                self.assistant.converse("Private message")
        self.assertEqual(self.history.recent(), [])
        self.assertNotIn("Private message", str(logs.output))


class OllamaTests(unittest.TestCase):
    def setUp(self):
        self.provider = OllamaProvider()
        self.provider._opener = Mock()

    def set_stream(self, *events):
        self.provider._opener.open.return_value = BytesIO(
            b"\n".join(json.dumps(event).encode() for event in events)
        )

    def test_fast_disables_thinking_and_validates_the_answer_field(self):
        self.set_stream({"message": {"content": '{"answer":"Yes, Sir."}'}},
                        {"done": True, "done_reason": "stop",
                                                   "eval_count": 4, "eval_duration": 200_000_000})
        result = self.provider.respond([Message("system", "Style"), Message("user", "नमस्ते")], Mode.FAST)
        body = json.loads(self.provider._opener.open.call_args.args[0].data)
        self.assertIs(body["think"], False)
        self.assertEqual(body["format"]["required"], ["answer"])
        self.assertEqual(body["messages"][1]["content"], "नमस्ते")
        self.assertEqual(result.text, "Yes, Sir.")
        self.assertEqual(result.tokens_per_second, 20)

    def test_deep_uses_chat_and_discards_thinking_channel(self):
        self.set_stream({"message": {"thinking": "Private reasoning"}},
                        {"message": {"content": "Yes, Sir."}}, {"done": True, "done_reason": "stop"})
        result = self.provider.respond([Message("user", "Explain")], Mode.DEEP)
        request = self.provider._opener.open.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/api/chat"))
        self.assertIs(json.loads(request.data)["think"], True)
        self.assertEqual(result.text, "Yes, Sir.")

    def test_incomplete_and_malformed_replies_fail(self):
        for stream in (BytesIO(b"{}"), BytesIO(b"[]"), BytesIO(b"not json"),
                       BytesIO(b'{"response":"partial","done":true,"done_reason":"length"}')):
            self.provider._opener.open.return_value = stream
            with self.assertRaises(ProviderError):
                self.provider.respond([Message("system", "Style")], Mode.FAST)

    def test_offline_error_and_cloud_disabled(self):
        self.provider._opener.open.side_effect = URLError("connection refused")
        with self.assertRaisesRegex(ProviderError, "local Ollama"):
            self.provider.respond([Message("system", "Style")], Mode.FAST)
        with self.assertRaisesRegex(ProviderError, "future opt-in"):
            create_provider("openai")


class StorageTests(unittest.TestCase):
    def test_persistence_budget_and_clear(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "history.sqlite"
            history = History(path)
            history.add("नमस्ते", "नमस्ते, Sir")
            history.close()
            history = History(path)
            try:
                self.assertEqual(history.recent()[0].content, "नमस्ते")
                self.assertEqual(history.recent(1), [])
                history.clear()
                self.assertEqual(history.recent(), [])
            finally:
                history.close()

    def test_onedrive_destination_is_rejected(self):
        root = Path.home() / "OneDriveFixture"
        with patch.dict("os.environ", {"OneDrive": str(root), "LOCALAPPDATA": str(root / "data")}):
            with self.assertRaises(UnsafeStorage):
                local_state_directory()

    def test_file_logging_contains_metadata_only(self):
        with TemporaryDirectory() as folder:
            configure_logging(Path(folder))
            try:
                history = History()
                provider = Mock()
                provider.respond.return_value = Reply("Private answer", 0, 1, 0, 2, 2)
                try:
                    Assistant(provider, history).converse("Private prompt")
                finally:
                    history.close()
                events = (Path(folder) / "events.log").read_text(encoding="utf-8")
                self.assertIn("generation_completed", events)
                self.assertNotIn("Private", events)
            finally:
                configure_logging(None)


class ApprovalTests(unittest.TestCase):
    def test_approval_is_explicit_scoped_and_single_use(self):
        gate = ApprovalGate()
        execute = Mock(return_value="executed")
        proposal = gate.propose(Module.GMAIL, "Send the reviewed draft", execute)
        with self.assertRaises(TypeError):
            gate.resolve(proposal.id, approved="yes")
        with self.assertRaises(ApprovalRequired):
            gate.resolve("unknown", approved=True)
        execute.assert_not_called()
        self.assertEqual(gate.resolve(proposal.id, approved=True), "executed")
        with self.assertRaises(ApprovalRequired):
            gate.resolve(proposal.id, approved=True)
        execute.assert_called_once_with()

    def test_declined_and_expired_actions_never_execute(self):
        clock = Mock(return_value=0)
        gate = ApprovalGate(clock)
        execute = Mock()
        declined = gate.propose(Module.TRADING, "Place reviewed order", execute)
        expired = gate.propose(Module.SMART_HOME, "Unlock reviewed door", execute)
        with self.assertRaises(ApprovalRequired):
            gate.resolve(declined.id, approved=False)
        clock.return_value = 120
        with self.assertRaises(ApprovalRequired):
            gate.resolve(expired.id, approved=True)
        execute.assert_not_called()
