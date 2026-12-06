from __future__ import annotations

from dataclasses import dataclass

import sounddevice as sd


CABLE_CAPTURE = "cable output"
CABLE_PLAYBACK = "cable input"
HEADSET = "razer raiju v3 pro"


@dataclass
class AudioRoute:
    input_id: int | None
    output_id: int | None
    rate: int
    input_channels: int
    output_channels: int
    cable_id: int | None = None

    @classmethod
    def windows(cls, source: str, input_id: int | None, output_id: int | None) -> AudioRoute:
        host = next((api for api in sd.query_hostapis() if api["name"] == "Windows WASAPI"), None)
        if host is None:
            raise RuntimeError("The Windows profile requires a Windows WASAPI audio host.")

        devices = {index: sd.query_devices(index) for index in host["devices"]}
        capture = {index: info for index, info in devices.items() if info["max_input_channels"]}
        render = {index: info for index, info in devices.items() if info["max_output_channels"]}

        def find(endpoints: dict, fragment: str, default: int | None = None) -> int | None:
            return next(
                (index for index, info in endpoints.items() if fragment in info["name"].lower()),
                default,
            )

        cable_id = None
        if source == "system":
            cable_id = find(render, CABLE_PLAYBACK)
            if input_id is None:
                input_id = find(capture, CABLE_CAPTURE)
            if input_id is None or cable_id is None:
                raise RuntimeError(
                    "Windows system audio needs VB-CABLE. Install it from "
                    "https://vb-audio.com/Cable/ and reopen the terminal."
                )
            if input_id not in capture or CABLE_CAPTURE not in capture[input_id]["name"].lower():
                raise RuntimeError("System audio input must be the WASAPI CABLE Output endpoint.")
        elif input_id is None:
            input_id = find(capture, HEADSET, host["default_input_device"])

        if output_id is None:
            default = host["default_output_device"]
            if default == cable_id:
                default = next((index for index in render if index != cable_id), None)
            output_id = find(render, HEADSET, default)

        if input_id not in capture or output_id not in render:
            raise RuntimeError("Choose WASAPI capture and playback IDs from --print-devices.")
        if cable_id is not None and CABLE_PLAYBACK in render[output_id]["name"].lower():
            raise RuntimeError("Choose a physical playback device as the output to avoid feedback.")

        capture_channels = min(2, capture[input_id]["max_input_channels"]) if source == "system" else 1
        playback_channels = min(2, render[output_id]["max_output_channels"])
        rate = int(render[output_id]["default_samplerate"])
        return cls(input_id, output_id, rate, capture_channels, playback_channels, cable_id)

    def describe(self) -> str:
        source = sd.query_devices(self.input_id, kind="input")["name"]
        output = sd.query_devices(self.output_id, kind="output")["name"]
        return f"{source} -> {output} ({self.rate:,} Hz)"


def list_devices() -> None:
    print(sd.query_devices())
