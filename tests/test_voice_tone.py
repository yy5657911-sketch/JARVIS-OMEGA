import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from jarvis_omega.phonemes import EnglishPronunciation
from jarvis_omega.voice_tone import PRESETS, VoiceTone, shape_voice

try:
    import numpy as np
except ImportError:
    np = None


class PresetPronunciationTests(unittest.TestCase):
    def test_british_your_keeps_its_vowel(self):
        with TemporaryDirectory() as folder:
            lexicon = Path(folder) / "lexicon.txt"
            lexicon.write_text("your j ʊ ɹ\n", encoding="utf-8")
            pronunciation = EnglishPronunciation(str(lexicon))
            self.assertEqual(pronunciation.render("your", british=True), "jɔː")
            self.assertEqual(pronunciation.render("your"), "jʊɹ")


@unittest.skipIf(np is None, "NumPy is available in the optional voice environment")
class VoiceToneTests(unittest.TestCase):
    rate = 24000

    def sine(self, hz, seconds=1):
        return (0.15 * np.sin(2 * np.pi * hz * np.arange(round(seconds * self.rate)) / self.rate)
                ).astype("float32")

    def frequency(self, clip):
        spectrum = np.abs(np.fft.rfft(clip * np.hanning(len(clip))))
        return np.fft.rfftfreq(len(clip), 1 / self.rate)[np.argmax(spectrum)]

    def test_pitch_reduction_preserves_duration(self):
        original = self.sine(200)
        lowered = shape_voice(original, self.rate, VoiceTone("bm_lewis", -3, 0, 1, 0, 0))
        self.assertEqual(len(lowered), len(original))
        self.assertAlmostEqual(self.frequency(lowered), 168, delta=4)

    def test_slower_speed_preserves_pitch(self):
        original = self.sine(200)
        slower = shape_voice(original, self.rate, VoiceTone("bm_lewis", 0, 0, 0.85, 0, 0))
        self.assertEqual(len(slower), round(len(original) / 0.85))
        self.assertAlmostEqual(self.frequency(slower), 200, delta=4)

    def test_low_shelf_raises_bass_more_than_high_end(self):
        tone = VoiceTone("bm_lewis", 0, 6, 1, 0, 0)
        low, high = self.sine(100), self.sine(1800)
        self.assertGreater(np.std(shape_voice(low, self.rate, tone)), np.std(low) * 1.7)
        self.assertAlmostEqual(np.std(shape_voice(high, self.rate, tone)), np.std(high), delta=0.002)

    def test_presets_remain_finite_and_limit_peaks(self):
        signal = self.sine(110) * 16 + self.sine(420) * 2
        for tone in PRESETS.values():
            with self.subTest(tone=tone):
                clip = shape_voice(signal, self.rate, tone)
                self.assertTrue(np.isfinite(clip).all())
                self.assertLessEqual(np.max(np.abs(clip)), 0.961)
                self.assertGreater(np.std(clip), 0.05)

    def test_robot_adds_effect_without_changing_length(self):
        clip = self.sine(320)
        shaped = shape_voice(clip, self.rate, VoiceTone("bm_lewis", 0, 0, 1, 0.35, 0))
        self.assertEqual(len(shaped), len(clip))
        self.assertGreater(np.std(shaped - clip), 0.001)
        self.assertLess(np.std(shaped - clip), np.std(clip) * 0.25)
