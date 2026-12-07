"""Load the stable Python ABI DLL in Windows vcpkg builds."""

import ctypes
import os
import sys
from pathlib import Path


def load_windows_python_forwarder() -> None:
    """Preload python3.dll from the same vcpkg runtime used by this Python."""
    if os.name != "nt":
        return
    home = Path(sys.base_prefix)
    if (home.parent.name.lower(), home.name.lower()) != ("tools", "python3"):
        return
    forwarder = home.parent.parent / "bin" / "python3.dll"
    if forwarder.is_file():
        ctypes.WinDLL(str(forwarder))
