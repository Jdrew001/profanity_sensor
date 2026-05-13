import sounddevice as sd

def list_devices():
    """Prints all available audio devices to the console."""
    print(sd.query_devices())