"""Video and image-folder normalization into ordered RGB JPEG frames."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}
Progress = Callable[[float, str], None]


def _natural_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _cancelled(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise InterruptedError("Cancelled by user")


def _cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def _pil_image(path: Path):
    try:
        from PIL import Image
        return Image.open(path).convert("RGB")
    except ImportError as exc:
        raise RuntimeError("Install Pillow or OpenCV to read image files.") from exc


def _sharpness(path: Path) -> float:
    cv2 = _cv2()
    if cv2 is not None:
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            return 0.0
        return float(cv2.Laplacian(image, cv2.CV_64F).var())
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Blur filtering requires OpenCV or NumPy plus Pillow.") from exc
    with _pil_image(path) as rgb:
        image = rgb.convert("L")
        pixels = np.asarray(image, dtype=np.float32)
    # The finite-difference Laplacian matches the OpenCV variance score closely.
    laplacian = -4.0 * pixels[1:-1, 1:-1] + pixels[:-2, 1:-1] + pixels[2:, 1:-1] + pixels[1:-1, :-2] + pixels[1:-1, 2:]
    return float(laplacian.var())


def _write_jpeg(source: Path, destination: Path) -> None:
    cv2 = _cv2()
    if cv2 is not None:
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None or not cv2.imwrite(str(destination), image, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
            raise RuntimeError(f"Could not decode or write image: {source}")
        return
    image = _pil_image(source)
    image.save(destination, format="JPEG", quality=95)


def _video_duration(video: Path) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        result = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(video)],
            capture_output=True, text=True, timeout=10, check=False,
        )
        duration = float(result.stdout.strip())
        return duration if result.returncode == 0 and duration > 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _extract_ffmpeg(video: Path, temporary: Path, fps: float, max_frames: int, cancel: threading.Event, progress: Progress) -> list[Path]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg was not found on PATH")
    pattern = temporary / "candidate_%08d.jpg"
    duration = _video_duration(video)
    decode_target = min(duration, max_frames / fps) if duration else None
    started = time.monotonic()
    progress(0.02, f"Extracting video at {fps:g} FPS, capped at {max_frames} frames. Large videos may take time to decode...")
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-stats_period", "0.5", "-progress", "pipe:1", "-i", str(video), "-vf", f"fps={fps:.6f}", "-frames:v", str(max_frames), "-q:v", "2", str(pattern)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", bufsize=1)
    elapsed_output = 0.0
    while True:
        if cancel.is_set():
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
            raise InterruptedError("Cancelled during FFmpeg extraction")
        if process.stdout is None:
            break
        line = process.stdout.readline()
        if not line:
            if process.poll() is not None:
                break
            continue
        key, separator, value = line.strip().partition("=")
        if separator and key in {"out_time_us", "out_time_ms"}:
            try:
                elapsed_output = max(0.0, float(value) / 1_000_000.0)
            except ValueError:
                pass
            if decode_target:
                fraction = min(0.99, elapsed_output / decode_target)
                progress(0.02 + 0.13 * fraction, f"Extracting video frames: {elapsed_output:.0f}/{decode_target:.0f} seconds decoded")
            else:
                progress(0.02, f"Extracting video frames: {time.monotonic() - started:.0f} seconds elapsed")
    stderr = process.stderr.read() if process.stderr else ""
    if process.returncode:
        raise RuntimeError(f"FFmpeg extraction failed: {stderr.strip() or process.returncode}")
    return sorted(temporary.glob("candidate_*.jpg"), key=_natural_key)


def _extract_opencv(video: Path, temporary: Path, fps: float, max_frames: int, cancel: threading.Event, progress: Progress) -> list[Path]:
    cv2 = _cv2()
    if cv2 is None:
        raise RuntimeError("Video extraction needs ffmpeg on PATH or the opencv-python package.")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    source_fps = source_fps if source_fps > 0 else fps
    interval = max(1, int(round(source_fps / fps)))
    total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    decode_target = min(total_frames, max_frames * interval) if total_frames > 0 else 0
    candidates: list[Path] = []
    frame_index = 0
    try:
        while len(candidates) < max_frames:
            _cancelled(cancel)
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % interval == 0:
                path = temporary / f"candidate_{len(candidates) + 1:08d}.jpg"
                if not cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise RuntimeError(f"OpenCV could not write frame {frame_index}")
                candidates.append(path)
            frame_index += 1
            if frame_index % 120 == 0:
                fraction = min(1.0, frame_index / decode_target) if decode_target > 0 else 0.0
                progress(0.02 + 0.13 * fraction, f"Decoding video frame {frame_index:.0f}" + (f"/{decode_target:.0f} sampled range" if decode_target > 0 else ""))
    finally:
        capture.release()
    return candidates


def extract_frames(
    input_path: str | Path,
    output_images: str | Path,
    *,
    is_image_dir: bool,
    fps: float,
    blur_filter: bool,
    blur_threshold: float,
    max_frames: int,
    cancel: threading.Event,
    progress: Progress,
) -> list[Path]:
    """Write sorted frame_000001.jpg files and return their paths."""
    if not 0.1 <= fps <= 60.0:
        raise ValueError("Target FPS must be between 0.1 and 60.")
    if max_frames < 8:
        raise ValueError("Maximum input frames must be at least 8 for streaming initialization.")
    if blur_threshold < 0:
        raise ValueError("Blur threshold cannot be negative.")
    source = Path(input_path).expanduser().resolve()
    output = Path(output_images).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Input path does not exist: {source}")
    if is_image_dir and not source.is_dir():
        raise NotADirectoryError(f"Image input is not a directory: {source}")
    if not is_image_dir and source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension: {source.suffix or '(none)'}")
    if is_image_dir and source == output:
        raise ValueError("Use an output folder separate from the source image folder.")
    output.mkdir(parents=True, exist_ok=True)
    existing = list(output.iterdir())
    if existing:
        raise FileExistsError(f"Output images folder is not empty: {output}")

    temporary = output.parent / f".{output.name}_extract_tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        if is_image_dir:
            sources = sorted((p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS), key=_natural_key)[:max_frames]
            if not sources:
                raise ValueError(f"No supported images found in {source}")
            candidates: list[Path] = []
            for i, image in enumerate(sources, 1):
                _cancelled(cancel)
                temp_path = temporary / f"candidate_{i:08d}.jpg"
                _write_jpeg(image, temp_path)
                candidates.append(temp_path)
                if i % 20 == 0:
                    progress(0.1 * i / len(sources), f"Normalizing images {i}/{len(sources)}")
        else:
            candidates = []
            try:
                candidates = _extract_ffmpeg(source, temporary, fps, max_frames, cancel, progress)
            except FileNotFoundError:
                candidates = _extract_opencv(source, temporary, fps, max_frames, cancel, progress)

        if blur_filter and _cv2() is None:
            raise RuntimeError("Blur filtering requires opencv-python. Install it, or turn off the blur filter.")
        kept: list[Path] = []
        for i, candidate in enumerate(candidates, 1):
            _cancelled(cancel)
            if not blur_filter or _sharpness(candidate) >= blur_threshold:
                kept.append(candidate)
            if i % 20 == 0:
                progress(0.15 + 0.03 * i / max(1, len(candidates)), f"Filtering frames {i}/{len(candidates)}")
        if len(kept) < 8:
            raise ValueError(f"LingBot-Map streaming needs at least 8 usable frames; found {len(kept)}.")
        frame_paths: list[Path] = []
        for i, candidate in enumerate(kept, 1):
            _cancelled(cancel)
            destination = output / f"frame_{i:06d}.jpg"
            shutil.move(str(candidate), str(destination))
            frame_paths.append(destination)
        progress(0.2, f"Prepared {len(frame_paths)} RGB frames")
        return frame_paths
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
