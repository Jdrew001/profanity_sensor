"""Windowed entry point for the packaged Windows app."""
import multiprocessing
import sys


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from censor_stream.desktop import main

    main(sys.argv[1:], start_system=True)
