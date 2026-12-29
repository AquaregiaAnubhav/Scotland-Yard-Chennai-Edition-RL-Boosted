"""Open the viewer in Brave if it is installed, otherwise in the usual browser."""
import os
import subprocess
import webbrowser
from pathlib import Path

BRAVE_PLACES = [Path(os.environ[folder], "BraveSoftware/Brave-Browser/Application/brave.exe")
                for folder in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
                if folder in os.environ]


def open_page(address):
    for brave in BRAVE_PLACES:
        if brave.exists():
            subprocess.Popen([str(brave), address], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return
    webbrowser.open(address)
