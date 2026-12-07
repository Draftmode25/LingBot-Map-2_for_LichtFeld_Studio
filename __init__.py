"""LichtFeld Studio integration for LingBot-Map 2.0."""

from __future__ import annotations

import lichtfeld as lf

from .native_runtime import load_windows_python_forwarder
from .panels.main_panel import LingBotMapPanel


def on_load() -> None:
    """Register the plugin panel with LichtFeld Studio."""
    try:
        load_windows_python_forwarder()
    except OSError as exc:
        lf.log.warn(f"LingBot-Map could not preload LichtFeld's python3.dll: {exc}")
    try:
        lf.register_class(LingBotMapPanel)
        lf.log.info("LingBot-Map 2 plugin loaded")
    except Exception as exc:  # Keep plugin errors out of the host C++ boundary.
        lf.log.error(f"LingBot-Map 2 could not register its panel: {exc}")


def on_unload() -> None:
    """Stop background work and unregister the panel."""
    try:
        LingBotMapPanel.shutdown()
        lf.unregister_class(LingBotMapPanel)
        lf.log.info("LingBot-Map 2 plugin unloaded")
    except Exception as exc:
        lf.log.warn(f"LingBot-Map 2 unload cleanup reported: {exc}")
