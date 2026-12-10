"""Orchestrate extraction, inference, COLMAP export and GPU teardown."""

from __future__ import annotations

import threading
from pathlib import Path
import re
from typing import Any, Callable

from .colmap import DEPTH_MARKER, export_colmap
from .extraction import extract_frames
from .reconstruction import run_streaming


Progress = Callable[[float, str], None]


def is_link(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def partial_output_files(output: Path) -> list[Path]:
    """Identify files a retry can replace, rejecting everything else."""
    allowed = {
        ("images",): r"frame_\d{6}\.jpg",
        ("sparse", "0"): r"cameras\.txt|images\.txt|points3D\.txt",
        ("depths",): rf"frame_\d{{6}}\.(tiff|tmp)|{re.escape(DEPTH_MARKER)}",
    }
    directories = {("sparse",), *allowed}
    files = []
    for item in output.rglob("*"):
        relative = item.relative_to(output)
        if is_link(item):
            raise FileExistsError(f"Refusing to follow a link in a partial dataset: {item}")
        if item.is_dir() and relative.parts in directories:
            continue
        pattern = allowed.get(relative.parts[:-1])
        if not item.is_file() or not pattern or not re.fullmatch(pattern, item.name, re.IGNORECASE):
            raise FileExistsError(f"Refusing to overwrite an unrecognized output item: {item}")
        files.append(item)
    return files


def run_pipeline(settings: dict[str, Any], cancel: threading.Event, progress: Progress) -> Path:
    """Produce or safely retry the per-input dataset directory."""
    if int(settings["point_budget"]) < 1:
        raise ValueError("Initial point budget must be a positive integer.")
    if float(settings["conf_threshold"]) < 0:
        raise ValueError("Depth confidence threshold cannot be negative.")
    destination = Path(settings["output_dir"]).expanduser()
    if is_link(destination):
        raise FileExistsError(f"Choose a dataset output folder that is not a link: {destination}")
    output = destination.resolve()
    sparse0 = output / "sparse" / "0"
    if all((sparse0 / name).is_file() for name in ("cameras.txt", "images.txt", "points3D.txt")):
        raise FileExistsError(f"Output already contains a COLMAP dataset: {output}")
    images = output / "images"
    if output.exists():
        for item in partial_output_files(output):
            item.unlink()
    frames = extract_frames(
        settings["input_path"], images,
        is_image_dir=bool(settings["input_is_images"]),
        fps=float(settings["fps"]),
        blur_filter=bool(settings["blur_filter"]),
        blur_threshold=float(settings["blur_threshold"]),
        max_frames=int(settings["max_frames"]),
        cancel=cancel,
        progress=progress,
    )
    if cancel.is_set():
        raise InterruptedError("Cancelled before model loading")
    records, width, height = run_streaming(
        frames,
        model_source=settings["model_source"],
        checkpoint=settings["checkpoint"],
        config=settings["config"],
        offline=bool(settings["offline"]),
        keyframe_interval=int(settings["keyframe_interval"]),
        cancel=cancel,
        progress=progress,
    )
    if cancel.is_set():
        raise InterruptedError("Cancelled before COLMAP export")
    point_count, depth_count = export_colmap(
        output,
        frames,
        records,
        point_budget=int(settings["point_budget"]),
        confidence_threshold=float(settings["conf_threshold"]),
        processed_width=width,
        processed_height=height,
        write_depth_maps=bool(settings.get("write_depth_maps", True)),
        auto_level=bool(settings.get("auto_level", True)),
        geometry_profile=settings.get("geometry_profile", "Balanced"),
    )
    details = f"Wrote COLMAP cameras, poses and {point_count:,} initial points"
    if settings.get("write_depth_maps", True):
        details += f" plus {depth_count:,} confidence-filtered depth maps"
    if settings.get("auto_level", True):
        details += ". Aligned camera up with the viewport vertical."
    progress(0.98, details)
    return output
