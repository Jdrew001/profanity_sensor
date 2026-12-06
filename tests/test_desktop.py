import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from censor_stream.desktop import Desktop


@unittest.skipUnless(sys.platform == "win32", "Windows desktop UI")
class DesktopTests(unittest.TestCase):
    def test_packaged_app_starts_desktop_audio_once_if_available(self):
        for tab, cable, output, should_start in (
            ("live", True, 8, True),
            ("live", False, 8, False),
            ("live", True, None, False),
            ("media", True, 8, False),
        ):
            with self.subTest(tab=tab, cable=cable, output=output):
                app = Desktop(tab, start_system=True)
                devices = {"cable": cable, "preferred": output}
                with patch.object(app, "devices", return_value=devices), patch.object(app, "start_filter") as start:
                    app.bootstrap()
                    app.bootstrap()
                    if should_start:
                        start.assert_called_once_with("system", output)
                    else:
                        start.assert_not_called()

    def test_close_while_starting_does_not_open_audio_route(self):
        initializing, resume = threading.Event(), threading.Event()
        app = Desktop()
        with patch("censor_stream.processor.CensorLoop") as factory:
            def create(args):
                initializing.set()
                resume.wait(5)
                return factory.return_value
            factory.side_effect = create
            app.start_filter("system", None)
            try:
                self.assertTrue(initializing.wait(5))
                app.start_filter("system", None)
                app.stop_filter()
                self.assertEqual(app.state()["phase"], "stopping")
            finally:
                resume.set()
                app._close()
            self.assertEqual(factory.call_count, 1)
            factory.return_value.run.assert_not_called()
            self.assertEqual(app.state()["phase"], "idle")

    def test_stop_preserves_measured_stats_on_the_dashboard(self):
        app = Desktop()
        running, stopped = threading.Event(), threading.Event()
        with patch("censor_stream.processor.CensorLoop") as factory:
            loop = factory.return_value
            loop._delay_ms = [74, 80, 80]
            loop._spotter = SimpleNamespace(detections=2)
            loop.stop.side_effect = stopped.set
            def run(*, on_ready, on_level):
                on_ready()
                on_level(.01, .25)
                running.set()
                stopped.wait(5)
            loop.run.side_effect = run
            try:
                app.start_filter("mic", None)
                self.assertTrue(running.wait(5))
                self.assertEqual(app.state()["phase"], "running")
            finally:
                app._close()
            status = app.state()
            self.assertEqual((status["phase"], status["latency"], status["detections"]), ("idle", 80, 2))
            self.assertEqual(status["levels"], [(.01, .25)])
