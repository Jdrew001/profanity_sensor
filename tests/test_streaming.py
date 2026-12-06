import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from censor_stream.timeline import AnalysisWindow, DelayedAudio


class IncrementalAudioTests(unittest.TestCase):
    def test_contiguous_catchup_and_gap_at_capacity(self):
        timeline = DelayedAudio(2, delay=6, window=8, hop=2, lookahead=0)
        audio = np.arange(60, dtype=np.float32).reshape(30, 2)
        for start, end in [(0, 2), (2, 8), (8, 30)]:
            timeline.capture(audio[start:end])
            window = timeline.newest_window(incremental=True)
            expected = max(start, end - 8)
            self.assertEqual((window.start, window.commit_start, window.commit_end),
                             (expected, expected, end))
            np.testing.assert_array_equal(window.samples, audio[expected:end])
            self.assertIsNone(timeline.newest_window(incremental=True))


class WhisperMuteTests(unittest.TestCase):
    def test_word_timestamps_mute_only_the_matching_audio_and_dry_run_preserves_it(self):
        from censor_stream.__main__ import _build_parser, _resolve_options
        from censor_stream.processor import CensorLoop

        parser = _build_parser()
        options = ["--profile", "standard", "--no-vad", "--pad-ms", "0"]
        args = _resolve_options(parser, parser.parse_args(options))
        with patch("censor_stream.asr.load_model"), redirect_stdout(StringIO()):
            loop = CensorLoop(args)
        # Binary fractions give exact sample boundaries at the standard 16 kHz rate.
        words = [SimpleNamespace(word=" ship", start=0, end=0.125),
                 SimpleNamespace(word=" Shit!", start=0.125, end=0.25)]
        samples = np.full((loop.rate // 2, 1), 0.375, dtype=np.float32)
        window = AnalysisWindow(0, 64, 64, 64 + len(samples), samples)
        with patch("censor_stream.asr.transcribe_audio", return_value=[SimpleNamespace(words=words)]):
            self.assertEqual(loop._mute_spans(window), [(64 + loop.rate // 8, 64 + loop.rate // 4)])
            loop.args.dry_run = True
            with redirect_stdout(StringIO()) as output:
                self.assertEqual(loop._mute_spans(window), [])
            self.assertIn("[CENSOR] shit", output.getvalue())


@unittest.skipUnless(sys.platform == "win32", "Windows keyword profile")
class StreamingKeywordTests(unittest.TestCase):
    def setUp(self):
        from censor_stream.spotter import StreamingSpotter

        self.decoder = Mock()
        self.decoder.seg.return_value = []
        with patch("censor_stream.spotter.Decoder", return_value=self.decoder):
            self.spotter = StreamingSpotter(16000, {"shit"}, 50)

    def chunk(self, start, epoch=0):
        return AnalysisWindow(epoch, start, start, start + 160,
                              np.full((160, 2), 0.2, dtype=np.float32))

    def keyword(self):
        return SimpleNamespace(word="target_shit_0", start_frame=1, end_frame=8, prob=.88)

    def test_early_mute_extends_into_future_samples_and_resets_on_gap(self):
        for pos in range(0, 1600, 160):
            self.spotter.mute_spans(self.chunk(pos))
        self.decoder.seg.return_value = [self.keyword()]
        first = self.spotter.mute_spans(self.chunk(1600))
        self.assertEqual(self.spotter.detections, 1)
        self.assertLess(first[0][0], 1600)
        self.assertEqual(first[0][1], 1760)
        self.decoder.seg.return_value = []
        continued = self.spotter.mute_spans(self.chunk(1760))
        self.assertEqual(continued, [(1760, 1920)])
        self.assertEqual(self.spotter.mute_spans(self.chunk(3000)), [])
        self.assertEqual(self.decoder.start_utt.call_count, 2)

    def test_better_confusable_suppresses_mute(self):
        for pos in range(0, 1600, 160):
            self.spotter.mute_spans(self.chunk(pos))
        rival = SimpleNamespace(word="clean_shit_0", start_frame=1, end_frame=8, prob=.91)
        self.decoder.seg.return_value = [self.keyword(), rival]
        self.assertEqual(self.spotter.mute_spans(self.chunk(1600)), [])
        self.assertEqual(self.spotter.detections, 0)

    def test_prefix_can_be_revoked_by_later_clean_word_or_confirmed(self):
        prefix = SimpleNamespace(word="prefix_shit_0", start_frame=1, end_frame=7, prob=.92)
        rival = SimpleNamespace(word="clean_shit_0", start_frame=1, end_frame=8, prob=.94)
        for pos in range(0, 1600, 160):
            self.spotter.mute_spans(self.chunk(pos))
        self.decoder.seg.return_value = [prefix]
        self.assertEqual(self.spotter.mute_spans(self.chunk(1600)), [])
        self.assertTrue(self.spotter.provisional)
        self.decoder.seg.return_value = [prefix, rival]
        self.assertEqual(self.spotter.mute_spans(self.chunk(1760)), [])
        self.assertFalse(self.spotter.provisional)
        self.assertEqual(self.spotter.detections, 0)

        self.decoder.seg.return_value = [self.keyword()]
        self.assertTrue(self.spotter.mute_spans(self.chunk(1920)))
        self.assertFalse(self.spotter.provisional)
        self.assertEqual(self.spotter.detections, 1)

    def test_live_defaults_preserve_existing_whisper_choice(self):
        from censor_stream.__main__ import _build_parser, _resolve_options

        parser = _build_parser()
        def options(argv):
            return _resolve_options(parser, parser.parse_args(argv))
        desktop = options(["--source", "system"])
        self.assertEqual((desktop.profile, desktop.latency_ms, desktop.chunk_ms),
                         ("windows-live", 70, 10))
        self.assertEqual(options(["--profile", "windows-fast"]).latency_ms, 900)
        self.assertEqual(options(["--source", "system", "--model", "base.en"]).profile,
                         "windows-fast")
