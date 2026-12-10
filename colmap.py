"""COLMAP text export and point cloud generation from LingBot predictions."""

from __future__ import annotations

import math
import importlib
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # Keep dependency status visible inside LichtFeld.
    np = None  # type: ignore[assignment]

from .extraction import _pil_image


DEPTH_MARKER = ".lingbot_depth"


def _require_numpy():
    """Refresh NumPy lazily after dependency installation in a live session."""
    global np
    if np is None:
        importlib.invalidate_caches()
        try:
            np = importlib.import_module("numpy")
        except ImportError as exc:
            raise RuntimeError(
                "NumPy is missing from this LichtFeld plugin session. Click Install / Repair Dependencies, then retry. "
                "If installation just finished, restart LichtFeld Studio to refresh its Python paths."
            ) from exc
    return np


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _rotation_to_quaternion(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Return normalized Hamilton quaternion in COLMAP qw,qx,qy,qz order."""
    m = rotation
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw, qx, qy, qz = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw, qx, qy, qz = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw, qx, qy, qz = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw, qx, qy, qz = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.asarray([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    return tuple(float(x) for x in q)


def _processed_rgb(path: Path, width: int, height: int) -> np.ndarray:
    """Reproduce LingBot's aspect-preserving cover resize and center crop."""
    cv2 = None
    try:
        import cv2 as cv2_module
        cv2 = cv2_module
    except ImportError:
        pass
    if cv2 is not None:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Cannot read image for point color sampling: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h0, w0 = rgb.shape[:2]
        scale = max(width / w0, height / h0)
        resized = cv2.resize(rgb, (int(round(w0 * scale)), int(round(h0 * scale))), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        y0 = max(0, (resized.shape[0] - height) // 2)
        x0 = max(0, (resized.shape[1] - width) // 2)
        return resized[y0:y0 + height, x0:x0 + width]
    image = _pil_image(path)
    w0, h0 = image.size
    scale = max(width / w0, height / h0)
    rw, rh = int(round(w0 * scale)), int(round(h0 * scale))
    image = image.resize((rw, rh))
    x0, y0 = max(0, (rw - width) // 2), max(0, (rh - height) // 2)
    return np.asarray(image.crop((x0, y0, x0 + width, y0 + height)))


def _camera_up_level_rotation(records: list[dict[str, Any]]) -> np.ndarray:
    """Rotate estimated up to dataset -Y, which LichtFeld displays as +Y."""
    ups = []
    for record in records:
        pose = _as_numpy(record["pose"]).reshape(4, 4).astype(np.float64)
        up = -pose[:3, :3][:, 1]  # LingBot camera coordinates are x-right, y-down, z-forward.
        length = float(np.linalg.norm(up))
        if np.isfinite(length) and length > 1e-8:
            ups.append(up / length)
    if not ups:
        raise ValueError("Cannot auto-level: LingBot did not return valid camera rotations.")

    up = np.median(np.stack(ups), axis=0)
    length = float(np.linalg.norm(up))
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("Cannot auto-level: camera up directions disagree too strongly.")
    up /= length
    target = np.asarray([0.0, -1.0, 0.0], dtype=np.float64)
    cosine = float(np.clip(np.dot(up, target), -1.0, 1.0))
    axis = np.cross(up, target)
    sine = float(np.linalg.norm(axis))
    if sine < 1e-10:
        if cosine >= 0:
            return np.eye(3, dtype=np.float64)
        return np.asarray([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    axis /= sine
    skew = np.asarray([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + skew * sine + (skew @ skew) * (1.0 - cosine)


def _write_depth_sidecar(
    depth_dir: Path,
    image_path: Path,
    depth: np.ndarray,
    valid: np.ndarray,
    *,
    source_size: tuple[int, int],
    model_size: tuple[int, int],
    resized_size: tuple[int, int],
    crop_origin: tuple[int, int],
) -> bool:
    """Save a confidence-filtered float32 TIFF matching the source image aspect ratio."""
    from PIL import Image

    source_width, source_height = source_size
    processed_width, processed_height = model_size
    resized_width, resized_height = resized_size
    crop_left, crop_top = crop_origin
    output_scale = min(processed_width / source_width, processed_height / source_height)
    output_width = max(1, int(round(source_width * output_scale)))
    output_height = max(1, int(round(source_height * output_scale)))
    if abs(output_width * source_height / (output_height * source_width) - 1.0) > 0.009:
        # Extreme aspect ratios can exceed LichtFeld's 1% tolerance on rounding.
        output_width, output_height = source_size

    # Map pixel centers through the same cover resize and crop used for the
    # model. Nearest sampling avoids blending invalid and confident pixels.
    x = (np.arange(output_width) + 0.5) * (resized_width / output_width) - crop_left
    y = (np.arange(output_height) + 0.5) * (resized_height / output_height) - crop_top
    depth_height, depth_width = depth.shape
    ix = np.floor(x * (depth_width / processed_width)).astype(np.intp)
    iy = np.floor(y * (depth_height / processed_height)).astype(np.intp)
    inside_x = (ix >= 0) & (ix < depth_width)
    inside_y = (iy >= 0) & (iy < depth_height)
    sample = np.ix_(iy.clip(0, depth_height - 1), ix.clip(0, depth_width - 1))
    trusted = valid[sample] & inside_y[:, None] & inside_x[None, :]
    if not np.any(trusted):
        return False

    canvas = np.where(trusted, depth[sample], np.float32(0))
    depth_dir.mkdir(parents=True, exist_ok=True)
    target = depth_dir / f"{image_path.stem}.tiff"
    temporary = target.with_suffix(".tmp")
    try:
        Image.fromarray(canvas).save(temporary, format="TIFF", compression="tiff_adobe_deflate")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def _sample_indices(indices: np.ndarray, limit: int) -> np.ndarray:
    if len(indices) <= limit:
        return indices
    return indices[np.linspace(0, len(indices) - 1, limit, dtype=np.int64)]


def _seed_indices(
    depth: np.ndarray,
    confidence: np.ndarray,
    finite: np.ndarray,
    trusted: np.ndarray,
    limit: int,
    confidence_threshold: float,
    profile: str,
) -> np.ndarray:
    reliable = np.flatnonzero(trusted)
    if profile == "Balanced":
        return _sample_indices(reliable, limit)

    depths = depth.ravel()
    eligible = reliable
    if profile == "Distant surfaces":
        relaxed = min(confidence_threshold, max(1.0, confidence_threshold - 0.25))
        eligible = np.flatnonzero(finite & (confidence >= relaxed))
    if not eligible.size:
        return reliable

    # Depth has model-relative units. Split each view using its own reliable
    # median and keep some samples on both sides of the split.
    cutoff = np.median(depths[reliable if reliable.size else eligible])
    if profile == "Distant surfaces":
        favored = eligible[depths[eligible] > cutoff]
        other = reliable[depths[reliable] <= cutoff]
    else:
        favored = reliable[depths[reliable] <= cutoff]
        other = reliable[depths[reliable] > cutoff]
    favored_limit = min(len(favored), max(math.ceil(2 * limit / 3), limit - len(other)))
    return np.sort(np.concatenate((
        _sample_indices(favored, favored_limit),
        _sample_indices(other, limit - favored_limit),
    )))


def export_colmap(
    output_dir: str | Path,
    frame_paths: list[Path],
    records: list[dict[str, Any]],
    *,
    point_budget: int,
    confidence_threshold: float,
    processed_width: int,
    processed_height: int,
    write_depth_maps: bool = True,
    auto_level: bool = True,
    geometry_profile: str = "Balanced",
) -> tuple[int, int]:
    """Write COLMAP, confidence-filtered depth sidecars and return point/depth counts."""
    _require_numpy()
    if len(frame_paths) != len(records):
        raise ValueError(f"Pose coverage mismatch: {len(records)} predictions for {len(frame_paths)} images")
    sparse = Path(output_dir) / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)
    depth_dir = Path(output_dir) / "depths"
    level_rotation = _camera_up_level_rotation(records) if auto_level else np.eye(3, dtype=np.float64)
    camera_lines = ["# Camera list with one line of data per camera:", "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]"]
    image_lines = ["# Image list with two lines of data per image:", "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME", "# POINTS2D[] as (X, Y, POINT3D_ID)"]
    point_parts: list[np.ndarray] = []
    color_parts: list[np.ndarray] = []
    depth_map_count = 0
    per_frame_limit = max(1, math.ceil(point_budget / max(1, len(records))))
    for image_id, (image_path, record) in enumerate(zip(frame_paths, records), 1):
        c2w = _as_numpy(record["pose"]).reshape(4, 4).astype(np.float64)
        c2w[:3, :3] = level_rotation @ c2w[:3, :3]
        c2w[:3, 3] = level_rotation @ c2w[:3, 3]
        intrinsics = _as_numpy(record["intrinsics"]).reshape(3, 3).astype(np.float64)
        depth = _as_numpy(record["depth"]).squeeze().astype(np.float32)
        confidence = _as_numpy(record["confidence"]).squeeze().astype(np.float32)
        h, w = depth.shape
        if confidence.shape != (h, w):
            raise ValueError(f"Depth and confidence dimensions differ for {image_path.name}")
        finite = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence)
        valid = finite & (confidence >= confidence_threshold)
        source_rgb = _processed_rgb(image_path, processed_width, processed_height)
        if (h, w) != (processed_height, processed_width):
            cv2 = None
            try:
                import cv2 as cv2_module
                cv2 = cv2_module
            except ImportError:
                pass
            if cv2 is not None:
                source_rgb = cv2.resize(source_rgb, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                from PIL import Image
                source_rgb = np.asarray(Image.fromarray(source_rgb).resize((w, h)))
        original = _pil_image(image_path)
        width, height = original.size
        original.close()
        # LingBot center-crops after a cover resize. Undo that image transform
        # when exporting intrinsics for the uncropped original JPEG.
        scale = max(processed_width / width, processed_height / height)
        resized_width, resized_height = int(round(width * scale)), int(round(height * scale))
        crop_left = max(0, (resized_width - processed_width) // 2)
        crop_top = max(0, (resized_height - processed_height) // 2)
        scale_x, scale_y = resized_width / width, resized_height / height
        fx = intrinsics[0, 0] / scale_x
        fy = intrinsics[1, 1] / scale_y
        cx = (intrinsics[0, 2] + crop_left) / scale_x
        cy = (intrinsics[1, 2] + crop_top) / scale_y
        if write_depth_maps and _write_depth_sidecar(
            depth_dir, image_path, depth, valid,
            source_size=(width, height),
            model_size=(processed_width, processed_height),
            resized_size=(resized_width, resized_height),
            crop_origin=(crop_left, crop_top),
        ):
            depth_map_count += 1
        camera_id = image_id
        camera_lines.append(f"{camera_id} PINHOLE {width} {height} {fx:.9f} {fy:.9f} {cx:.9f} {cy:.9f}")

        w2c = np.linalg.inv(c2w)
        qw, qx, qy, qz = _rotation_to_quaternion(w2c[:3, :3])
        tx, ty, tz = w2c[:3, 3]
        image_lines.append(f"{image_id} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} {tx:.9f} {ty:.9f} {tz:.9f} {camera_id} {image_path.name}")
        image_lines.append("")  # No 2D tracks have been associated yet.

        indices = _seed_indices(depth, confidence, finite, valid, per_frame_limit, confidence_threshold, geometry_profile)
        if indices.size:
            y, x = (indices // w).astype(np.float32), (indices % w).astype(np.float32)
            z = depth.ravel()[indices]
            camera_xyz = np.stack(((x - intrinsics[0, 2]) * z / intrinsics[0, 0], (y - intrinsics[1, 2]) * z / intrinsics[1, 1], z), axis=1).astype(np.float64)
            world = camera_xyz @ c2w[:3, :3].T + c2w[:3, 3]
            rgb = source_rgb.reshape(-1, 3)[indices].astype(np.uint8)
            point_parts.append(world.astype(np.float32))
            color_parts.append(rgb)

    points = np.concatenate(point_parts, axis=0) if point_parts else np.empty((0, 3), dtype=np.float32)
    colors = np.concatenate(color_parts, axis=0) if color_parts else np.empty((0, 3), dtype=np.uint8)
    if len(points) > point_budget:
        keep = np.linspace(0, len(points) - 1, point_budget, dtype=np.int64)
        points, colors = points[keep], colors[keep]
    point_lines = ["# 3D point list with one line of data per point:", "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for index, (point, color) in enumerate(zip(points, colors), 1):
        point_lines.append(f"{index} {point[0]:.7f} {point[1]:.7f} {point[2]:.7f} {int(color[0])} {int(color[1])} {int(color[2])} 0.0")
    if depth_map_count:
        (depth_dir / DEPTH_MARKER).write_text("float32 camera-Z depth in reconstruction units\n", encoding="utf-8")
    (sparse / "cameras.txt").write_text("\n".join(camera_lines) + "\n", encoding="utf-8")
    (sparse / "images.txt").write_text("\n".join(image_lines) + "\n", encoding="utf-8")
    (sparse / "points3D.txt").write_text("\n".join(point_lines) + "\n", encoding="utf-8")
    return len(points), depth_map_count
