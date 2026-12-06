import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from censor_stream import media, player


class MediaTests(unittest.TestCase):
    def test_prerecorded_copy_mutes_precise_stereo_interval_and_preserves_source(self):
        word = SimpleNamespace(word=" Shit!", start=.125, end=.25)
        with TemporaryDirectory() as temp:
            source, out = (Path(temp) / n for n in ("input.wav", "output.wav"))
            samples = np.tile(np.array([4100, -9300], dtype="<i2"), (48000, 1))
            wavfile.write(source, 48000, samples)
            original = source.read_bytes()
            with patch.object(media.asr, "load_model"), patch.object(
                media.asr, "transcribe_audio", return_value=[SimpleNamespace(words=[word])]
            ):
                media.prepare(source, out, "tiny.en", "cpu", 0)
                with self.assertRaises(FileExistsError):
                    media.prepare(source, out, "tiny.en", "cpu", 0)
            rate, output = wavfile.read(out)
            self.assertEqual(rate, 48000)
            expected = samples.astype(np.int32) << 16
            expected[6000:12000] = 0
            np.testing.assert_array_equal(output, expected)
            self.assertEqual(source.read_bytes(), original)

    def test_alignment_can_cover_a_word_ending_and_rejects_distant_boundaries(self):
        model = SimpleNamespace(model=SimpleNamespace(is_multilingual=False))
        word = SimpleNamespace(word=" shit", start=.125, end=.25)
        audio = np.zeros(16000, dtype=np.float32)
        with patch.object(media.asr, "transcribe_audio", return_value=[SimpleNamespace(words=[word])]):
            with patch.object(media, "aligned_bounds", return_value={0: (.12, .375)}):
                self.assertEqual(list(media.word_spans(model, audio, 0)), [(1920, 6000)])
            with patch.object(media, "aligned_bounds", return_value={0: (1.1, 1.25)}):
                self.assertEqual(list(media.word_spans(model, audio, 0)), [(2000, 4000)])

    def test_rolling_player_carries_a_match_across_a_block_even_if_next_pass_misses(self):
        frames = 2 * player.BLOCK + 480
        samples = np.tile(np.array([3212, -1234], dtype="<i2"), (frames, 1))
        intervals = [[(5 * media.RATE - 160, 5 * media.RATE + 320)], [], []]
        with patch.object(player, "word_spans", side_effect=intervals):
            dest = io.BytesIO()
            player.write_filtered(io.BytesIO(samples.tobytes()), dest, object(), 0)
        samples[player.BLOCK - 480:player.BLOCK + 960] = 0
        np.testing.assert_array_equal(np.frombuffer(dest.getvalue(), "<i2").reshape(-1, 2), samples)
