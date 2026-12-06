import unittest

import numpy as np

from censor_stream.timeline import DelayedAudio


class DelayedAudioTests(unittest.TestCase):
    def setUp(self):
        self.timeline = DelayedAudio(channels=2, delay=8, window=8, hop=2, lookahead=2)

    @staticmethod
    def stereo(n):
        return np.tile(np.array([0.25, 0.75], dtype=np.float32), (n, 1))

    def test_startup_holds_audio_and_keeps_clean_stereo(self):
        output = np.empty((4, 2), dtype=np.float32)
        self.timeline.capture(self.stereo(6))
        self.assertIsNone(self.timeline.render(output, mute_unchecked=True))
        np.testing.assert_array_equal(output, 0)
        self.timeline.complete(self.timeline.newest_window(), [])

        self.timeline.capture(self.stereo(6))
        self.assertEqual(self.timeline.render(output, mute_unchecked=True), 0)
        np.testing.assert_array_equal(output, self.stereo(4))

    def test_word_crossing_hops_mutes_both_channels_and_preserves_asr_input(self):
        self.timeline.capture(self.stereo(4))
        first = self.timeline.newest_window()
        self.assertEqual((first.start, first.commit_start, first.commit_end), (-4, 0, 2))
        self.timeline.complete(first, [(1, 3)])
        self.timeline.capture(self.stereo(2))
        second = self.timeline.newest_window()
        self.assertEqual((second.commit_start, second.commit_end), (2, 4))
        np.testing.assert_array_equal(second.samples[-6:], self.stereo(6))
        self.timeline.complete(second, [])

        self.timeline.capture(self.stereo(6))
        output = np.empty((4, 2), dtype=np.float32)
        self.timeline.render(output, mute_unchecked=True)
        np.testing.assert_array_equal(output[[0, 3]], self.stereo(2))
        np.testing.assert_array_equal(output[1:3], 0)

    def test_slow_analysis_mutes_only_unchecked_frames_and_recovers(self):
        timeline = DelayedAudio(channels=1, delay=6, window=8, hop=2, lookahead=2)
        output = np.empty((2, 2), dtype=np.float32)

        for _ in range(3):
            timeline.capture(np.ones((2, 1), dtype=np.float32))
            timeline.render(output, mute_unchecked=True)
        overdue = timeline.newest_window()
        timeline.capture(np.ones((2, 1), dtype=np.float32))
        self.assertEqual(timeline.render(output, mute_unchecked=True), 0)
        np.testing.assert_array_equal(output, 0)
        timeline.complete(overdue, [])

        for position in (2, 4):
            timeline.capture(np.ones((2, 1), dtype=np.float32))
            timeline.complete(timeline.newest_window(), [])
            self.assertEqual(timeline.render(output, mute_unchecked=True), position)
            np.testing.assert_array_equal(output, 1)

        timeline.capture(np.ones((2, 1), dtype=np.float32))
        timeline.complete(timeline.newest_window(), [])
        self.assertEqual(timeline.render(output, mute_unchecked=True), 6)
        np.testing.assert_array_equal(output, 1)
        self.assertEqual(timeline.muted_frames, 2)
        self.assertEqual(timeline.missing_frames, 0)

    def test_discontinuity_discards_results_from_old_epoch(self):
        self.timeline.capture(self.stereo(4))
        old = self.timeline.newest_window()
        self.timeline.capture(self.stereo(10), discontinuity=True)
        self.timeline.complete(old, [(4, 6)])
        output = np.empty((2, 2), dtype=np.float32)
        self.assertEqual(self.timeline.render(output, mute_unchecked=False), 4)
        np.testing.assert_array_equal(output, self.stereo(2))

    def test_releasing_a_prefix_restores_only_unplayed_unconfirmed_audio(self):
        self.timeline.capture(self.stereo(12))
        first = self.timeline.newest_window()
        self.timeline.complete(first, [(3, 4)], [(0, 6)])
        output = np.empty((2, 2), dtype=np.float32)
        self.assertEqual(self.timeline.render(output, mute_unchecked=False), 0)
        np.testing.assert_array_equal(output, 0)
        self.timeline.capture(self.stereo(2))
        self.timeline.complete(self.timeline.newest_window(), [], [])
        self.assertEqual(self.timeline.render(output, mute_unchecked=False), 2)
        np.testing.assert_array_equal(output[:1], self.stereo(1))
        np.testing.assert_array_equal(output[1], 0)
        self.assertEqual(self.timeline.render(output, mute_unchecked=False), 4)
        np.testing.assert_array_equal(output, self.stereo(2))

    def test_ring_wrap_preserves_absolute_positions(self):
        for _ in range(10):
            self.timeline.capture(self.stereo(2))
            window = self.timeline.newest_window()
            if window is not None:
                self.timeline.complete(window, [])
            self.timeline.render(np.empty((2, 2), dtype=np.float32), mute_unchecked=True)

        self.timeline.capture(self.stereo(2))
        window = self.timeline.newest_window()
        self.assertEqual((window.start, window.commit_end), (14, 20))
        np.testing.assert_array_equal(window.samples, self.stereo(8))
        self.timeline.complete(window, [(14, 17)])
        output = np.empty((2, 2), dtype=np.float32)
        self.assertEqual(self.timeline.render(output, mute_unchecked=True), 12)
        np.testing.assert_array_equal(output, self.stereo(2))
        self.assertEqual(self.timeline.render(output, mute_unchecked=True), 14)
        np.testing.assert_array_equal(output, 0)
        self.assertEqual(self.timeline.render(output, mute_unchecked=True), 16)
        np.testing.assert_array_equal(output[0], 0)
        np.testing.assert_array_equal(output[1:], self.stereo(1))


if __name__ == "__main__":
    unittest.main()
