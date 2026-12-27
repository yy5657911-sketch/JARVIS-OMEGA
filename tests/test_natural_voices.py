import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from jarvis_omega.phonemes import BritishPronunciation, EnglishPronunciation, british_sentences
from jarvis_omega.voice import VoiceEngines, playback_resample, shorten_tail_silence
from jarvis_omega.voice_compare import PASSAGE, VOICES
from jarvis_omega.voice_profiles import preferred_voice, remember_voice


class BritishTextTests(unittest.TestCase):
    def test_sentence_breaks_leave_abbreviations_decimals_and_contractions_intact(self):
        self.assertEqual(
            british_sentences("Dr. Patel’s GPU readout is 3.5 GB. It's ready, Sir."),
            ["Doctor Patel's G P U readout is three point five gigabytes.", "It's ready, Sir."],
        )

    def test_dictionary_precedence_and_word_endings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy, gold, silver = [root / item for item in ("old.txt", "gold.json", "silver.json")]
            legacy.write_text("flash f l æ ʃ\n", encoding="utf-8")
            gold.write_text(json.dumps({"flash": "flæʃ", "lock": "lɒk", "note": "nQt",
                                        "read": {"DEFAULT": "ɹiːd", "VBD": "ɹɛd"}}), encoding="utf-8")
            silver.write_text(json.dumps({"flash": "flɑʃ"}), encoding="utf-8")
            phonemes = BritishPronunciation(EnglishPronunciation(str(legacy)), gold, silver)
            self.assertEqual(phonemes.render("Flashes, locked, notes."), "flæʃɪz, lɒkt, nQts.")
            self.assertIn("ɹɛd", phonemes.render("I read it yesterday."))
            self.assertIn("ɹiːd", phonemes.render("I'll read it tomorrow."))

    def test_three_distinct_comparison_sources(self):
        self.assertEqual(set(VOICES), {"american", "neutral", "indian", "multilingual"})
        self.assertIn("checked the lights, locked the doors, and saved your notes", PASSAGE)

    def test_only_explicit_voice_selection_is_saved(self):
        with TemporaryDirectory() as directory:
            preference = Path(directory) / "preferred-voice.txt"
            self.assertEqual(preferred_voice(preference), "neutral")
            self.assertFalse(preference.exists())
            remember_voice(preference, "indian")
            self.assertEqual(preferred_voice(preference), "indian")

    def test_hinglish_uses_one_model_call_and_speaker_per_sentence(self):
        engines = VoiceEngines(Path("unused"))
        model = engines.kokoro_engine = Mock()
        model.return_value.phonemizer.render.return_value = "nQts"
        model.return_value.generate.return_value = ([0.5], 24000)
        engines.multilingual_sentence("मैंने notes रखे।")
        model.return_value.generate.assert_called_once()
        request = model.return_value.generate.call_args.kwargs
        self.assertEqual(request["speaker"], 33)
        self.assertIn("nQts", request["phonemes"])

    def test_playback_conversion_preserves_duration_and_pitch(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is installed in the voice environment")
        initial, target = 22050, 44100
        source = np.sin(2 * np.pi * 440 * np.arange(initial // 5) / initial).astype("float32")
        rendered = playback_resample(source, initial, target)
        self.assertEqual(len(rendered), target // 5)
        bins = np.fft.rfftfreq(len(rendered), 1 / target)
        self.assertAlmostEqual(bins[np.argmax(abs(np.fft.rfft(rendered)))], 440, delta=5)

    def test_pause_trim_preserves_the_quiet_word_ending(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is installed in the voice environment")
        source = np.r_[np.full(960, 0.2), np.zeros(240), np.full(240, 0.004), np.zeros(24000)]
        result = shorten_tail_silence(source, 24000)
        np.testing.assert_allclose(result[:1440], source[:1440], atol=1e-8)
        self.assertEqual(len(result), 1440 + 5280)
