from __future__ import annotations

import ctypes
from contextlib import contextmanager
from ctypes import wintypes

from comtypes import COMError
from pycaw.constants import DEVICE_STATE, EDataFlow, ERole
from pycaw.pycaw import AudioUtilities

_ROLES = (ERole.eConsole, ERole.eMultimedia, ERole.eCommunications)


@contextmanager
def _exclusive_routing():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle.restype = wintypes.BOOL

    ctypes.set_last_error(0)
    handle = kernel.CreateMutexW(None, False, r"Local\ProfanitySensorDesktopAudio")
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    try:
        if error == 183:  # ERROR_ALREADY_EXISTS
            raise RuntimeError("A system-audio censor is already running in this Windows session.")
        yield
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def route_default_playback(cable_name: str):
    """Route the Windows playback roles to the cable while the filter is running."""
    with _exclusive_routing():
        devices = AudioUtilities.GetAllDevices(EDataFlow.eRender.value, DEVICE_STATE.ACTIVE.value)
        matches = [device.id for device in devices if device.FriendlyName == cable_name]
        if len(matches) != 1:
            raise RuntimeError(f"Windows could not identify a unique playback endpoint for {cable_name}.")

        cable_id = matches[0]
        enumerator = AudioUtilities.GetDeviceEnumerator()

        def default_id(role: ERole) -> str:
            return enumerator.GetDefaultAudioEndpoint(EDataFlow.eRender.value, role.value).GetId()

        previous = {role: default_id(role) for role in _ROLES}
        try:
            for role, endpoint in previous.items():
                if endpoint != cable_id:
                    AudioUtilities.SetDefaultDevice(cable_id, [role])
            if any(default_id(role) != cable_id for role in _ROLES):
                raise RuntimeError("Windows did not switch all playback roles to VB-CABLE.")
            yield
        finally:
            failed = []
            for role, endpoint in previous.items():
                try:
                    if endpoint != cable_id and default_id(role) == cable_id:
                        AudioUtilities.SetDefaultDevice(endpoint, [role])
                except (COMError, OSError):
                    failed.append(role.name)
            if failed:
                roles = ", ".join(failed)
                raise RuntimeError(f"Set your playback device in Windows Sound settings. Restore failed for {roles}.")
