from pathlib import Path
from queue import Queue
from threading import Event
import unittest
from unittest.mock import Mock

from jarvis_omega.voice import Clip, Language, VoiceEngines, speech_parts, wake_phrase
from jarvis_omega.voice_app import VoiceApp
from jarvis_omega.guardian import Guardian
from jarvis_omega.phonemes import hindi_pronunciation, number_words
from jarvis_omega.speech_onnx import prompt_tokens


class VoiceTests(unittest.TestCase):
    def test_wake_phrase_is_exact_and_case_insensitive(self):
        for sample in ("Hey JARVIS!", "Hey, Jar Vis."):
            self.assertTrue(wake_phrase(sample))
        for sample in ("Jarvis", "They said hey Jarvis", "Hey Jarvis turn on the lights"):
            self.assertFalse(wake_phrase(sample))

    def test_hindi_and_english_routing(self):
        self.assertEqual(speech_parts("Sir, आज का weather forecast तैयार है।"),
                         [("en", "Sir,"), ("hi", "आज का"), ("en", "weather forecast"),
                          ("hi", "तैयार है।")])
        self.assertEqual(Language.HINDI.recognition_hint, "hi")
        self.assertEqual(Language.HINGLISH.recognition_hint, "")

    def test_local_pronunciation_expands_numbers_and_devanagari(self):
        self.assertEqual(number_words("42"), "forty two")
        self.assertEqual(number_words("207"), "two hundred seven")
        self.assertEqual(hindi_pronunciation("भारत।"), "bʰaːɾət̪.")

    def test_hindi_prompt_allows_byte_token_boundaries(self):
        letter = "क".encode()
        self.assertEqual(prompt_tokens("क", {1: letter[:1], 2: letter[1:]}, 3), [1, 2])

    def test_stopped_speech_does_not_generate_or_play(self):
        engines = VoiceEngines(Path("unused"))
        engines.british = Mock()
        audio = Mock()
        stop = Event()
        stop.set()
        engines.speak("Hello, Sir.", "bm_george", audio, stop, Mock())
        engines.british.assert_not_called()
        audio.play.assert_not_called()

    def test_english_fallback_and_hindi_piper(self):
        engines = VoiceEngines(Path("unused"))
        engines.british = Mock(side_effect=RuntimeError("Unavailable"))
        engines.fallback = Mock(return_value=Clip([0.1], 16000))
        audio, notify = Mock(), Mock()
        engines.speak("Sir, नमस्ते", "bm_george", audio, Event(), notify)
        self.assertEqual([call.args for call in engines.fallback.call_args_list],
                         [("Sir,", "en"), ("नमस्ते", "hi")])
        self.assertEqual(audio.play.call_count, 2)
        notify.assert_called_once()

    def test_busy_audio_job_prevents_overlapping_recording(self):
        app = VoiceApp.__new__(VoiceApp)
        app.guardian = Guardian()
        app.job = None
        app.jobs = Queue()
        app.stop_audio = Event()
        app.status = Mock()
        self.assertTrue(app.submit("sample", Mock()))
        self.assertFalse(app.submit("record", Mock()))
        self.assertEqual(app.jobs.qsize(), 1)

    def test_mute_cancels_live_capture(self):
        app = VoiceApp.__new__(VoiceApp)
        app.guardian = Guardian()
        app.job = "record"
        app.cancel_capture = Event()
        app.muted, app.text_only = Mock(), Mock()
        app.muted.get.return_value = True
        app.text_only.get.return_value = False
        app.audio_settings()
        self.assertTrue(app.cancel_capture.is_set())
