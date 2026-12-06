import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(sys.platform == "win32", "Windows Core Audio only")
class WindowsRoutingTests(unittest.TestCase):
    def setUp(self):
        from censor_stream import windows_audio

        self.routing = windows_audio
        self.roles = self.routing._ROLES
        self.defaults = {role.value: f"original-{role.value}" for role in self.roles}
        self.original = self.defaults.copy()

        def get_default(direction, role):
            return SimpleNamespace(GetId=lambda: self.defaults[role])

        devices = [SimpleNamespace(FriendlyName="CABLE Input", id="cable")]
        api = patch.object(
            windows_audio,
            "AudioUtilities",
            SimpleNamespace(
                GetAllDevices=lambda *args: devices,
                GetDeviceEnumerator=lambda: SimpleNamespace(GetDefaultAudioEndpoint=get_default),
                SetDefaultDevice=self.set_default,
            ),
        )
        routing_lock = patch.object(windows_audio, "_exclusive_routing", nullcontext)
        self.addCleanup(api.stop)
        self.addCleanup(routing_lock.stop)
        api.start()
        routing_lock.start()

    def set_default(self, endpoint, roles):
        self.defaults[roles[0].value] = endpoint

    def test_switch_restores_prior_endpoints_on_exit(self):
        with self.routing.route_default_playback("CABLE Input"):
            self.assertEqual(list(self.defaults.values()), ["cable"] * 3)
        self.assertEqual(self.defaults, self.original)

    def test_does_not_overwrite_a_user_change_during_playback(self):
        changed_role = self.roles[1].value
        with self.routing.route_default_playback("CABLE Input"):
            self.defaults[changed_role] = "user-choice"
        self.original[changed_role] = "user-choice"
        self.assertEqual(self.defaults, self.original)

    def test_partial_failure_restores_already_switched_roles(self):
        fail_role = self.roles[1]

        def set_default(endpoint, roles):
            if endpoint == "cable" and roles == [fail_role]:
                raise OSError("could not switch")
            self.set_default(endpoint, roles)

        with patch.object(self.routing.AudioUtilities, "SetDefaultDevice", set_default):
            with self.assertRaisesRegex(OSError, "could not switch"):
                with self.routing.route_default_playback("CABLE Input"):
                    self.fail("A partial switch must not start playback.")
        self.assertEqual(self.defaults, self.original)


if __name__ == "__main__":
    unittest.main()
