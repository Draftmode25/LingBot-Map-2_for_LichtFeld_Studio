"""Adapter for the documented LingBot-Map 2 streaming Python API."""

from __future__ import annotations

import importlib
import gc
import hashlib
import getpass
import os
import shutil
import subprocess
import tempfile
import threading
from math import sqrt
from pathlib import Path
from statistics import median
from typing import Any, Callable

try:
    import numpy as np
except ImportError:  # Keep the panel importable so it can explain missing deps.
    np = None  # type: ignore[assignment]


Progress = Callable[[float, str], None]


def _model_input_size(frame_paths: list[Path]) -> tuple[int, int]:
    """Match the source aspect ratio within the streaming model's usual pixel budget."""
    from PIL import Image

    ratios = []
    for path in frame_paths[::max(1, (len(frame_paths) + 4) // 5)]:
        with Image.open(path) as image:
            ratios.append(image.width / image.height)
    aspect = median(ratios)
    target_height = min(512.0, 512.0 / aspect, sqrt((512 * 288) / aspect))
    return (
        max(16, round(target_height * aspect / 16) * 16),
        max(16, round(target_height / 16) * 16),
    )


def _prepare_msvc_environment(progress: Progress) -> None:
    """Import Visual Studio's x64 compiler environment into this process on Windows.

    LichtFeld is often launched from Explorer, where cl.exe and the Windows SDK
    are not on PATH. FlashInfer's NVCC JIT build needs all of them, not just the
    nvcc executable. A temporary batch file is used because environment changes
    made by vcvars64.bat cannot otherwise be returned to the Python process.
    """
    if os.name != "nt":
        return

    if shutil.which("cl.exe") and os.environ.get("INCLUDE") and os.environ.get("LIB"):
        progress(0.188, f"Using configured MSVC host compiler: {shutil.which('cl.exe')}")
        return

    progress(0.184, "Configuring Visual Studio x64 C++ tools for CUDA...")
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    candidates = [
        Path(program_files_x86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe",
    ]
    vswhere = next((candidate for candidate in candidates if candidate.is_file()), None)
    if vswhere is None:
        raise RuntimeError(
            "CUDA FlashInfer kernels need Microsoft's x64 C++ compiler, but Visual Studio Installer (vswhere.exe) "
            "was not found. Install or modify Visual Studio 2022 with Desktop development with C++ (MSVC x64/x86 "
            "build tools and a Windows SDK), then restart LichtFeld Studio."
        )

    lookup = subprocess.run(
        [
            str(vswhere), "-latest", "-products", "*", "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath",
        ],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    install_path = next((line.strip() for line in lookup.stdout.splitlines() if line.strip()), "")
    if lookup.returncode != 0 or not install_path:
        raise RuntimeError(
            "Visual Studio was found, but its x64 MSVC build tools are not installed. "
            "Use Visual Studio Installer to add Desktop development with C++ (MSVC x64/x86 build tools and a Windows SDK), "
            "then restart LichtFeld Studio."
        )

    vcvars = Path(install_path) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
    if not vcvars.is_file():
        raise RuntimeError(f"Visual Studio x64 environment script is missing: {vcvars}")

    script_path: str | None = None
    try:
        fd, script_path = tempfile.mkstemp(prefix="lf_msvc_env_", suffix=".cmd")
        os.close(fd)
        script = (
            "@echo off\r\n"
            f'call "{vcvars}" >nul\r\n'
            "if errorlevel 1 exit /b %errorlevel%\r\n"
            "set\r\n"
        )
        Path(script_path).write_text(script, encoding="mbcs", newline="")
        comspec = os.environ.get("COMSPEC", r"C:\Windows\System32\cmd.exe")
        result = subprocess.run(
            [comspec, "/d", "/c", script_path],
            capture_output=True,
            text=True,
            encoding="mbcs",
            errors="replace",
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            details = (result.stderr or result.stdout).strip()
            raise RuntimeError(f"Visual Studio compiler initialization failed: {details or result.returncode}")

        # Keep only compiler and Windows SDK variables; do not import arbitrary
        # process state from the child command shell.
        compiler_variables = {
            "PATH", "INCLUDE", "LIB", "LIBPATH", "VCToolsInstallDir", "VCToolsVersion",
            "WindowsSdkDir", "WindowsSDKVersion", "UniversalCRTSdkDir", "UCRTVersion",
            "VCINSTALLDIR", "VSINSTALLDIR", "VisualStudioVersion", "VSCMD_VER",
            "VSCMD_ARG_TGT_ARCH", "VSCMD_ARG_HOST_ARCH", "CL", "_CL_",
        }
        discovered: dict[str, str] = {}
        compiler_variables_upper = {name.upper() for name in compiler_variables}
        for line in result.stdout.splitlines():
            key, separator, value = line.partition("=")
            normalized_key = key.upper()
            if separator and normalized_key in compiler_variables_upper:
                discovered[normalized_key] = value
        os.environ.update(discovered)
        compiler = shutil.which("cl.exe")
        if not compiler or not os.environ.get("INCLUDE") or not os.environ.get("LIB"):
            raise RuntimeError(
                "Visual Studio's setup script ran, but cl.exe or its Windows SDK include/library paths were not available. "
                "Repair the VS 2022 Desktop development with C++ workload and restart LichtFeld Studio."
            )
        progress(0.188, f"Using MSVC host compiler: {compiler}")
    except OSError as exc:
        raise RuntimeError(f"Could not configure the Visual Studio C++ environment: {exc}") from exc
    finally:
        if script_path:
            try:
                os.unlink(script_path)
            except OSError:
                pass


def _require_numpy():
    """Refresh NumPy lazily so an install can recover a loaded plugin module."""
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


def _numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _prepare_flashinfer_cache(progress: Progress) -> Path | None:
    """Keep FlashInfer's generated CUDA paths short enough for Windows Ninja."""
    if os.name != "nt":
        return None

    system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
    drive = Path(system_root).drive or Path.home().drive or Path.cwd().drive
    if not drive:
        raise RuntimeError("Cannot determine the Windows system drive for FlashInfer's short kernel cache.")
    identity = f"{os.environ.get('USERDOMAIN', '')}\\{os.environ.get('USERNAME', '')}".strip("\\") or getpass.getuser()
    # One-character directory names are needed here: FlashInfer repeats its
    # long kernel configuration in both the directory and source filename.
    # The ACL and marker make an existing candidate reusable only by its owner.
    cache_candidates = [Path(drive + "\\") / letter for letter in "zyxwvutsrqponmlkjihgfed"]
    icacls = Path(system_root) / "System32" / "icacls.exe"
    if not icacls.is_file():
        raise RuntimeError(f"Windows ACL utility is missing: {icacls}")

    account = f"{os.environ.get('USERDOMAIN', '')}\\{os.environ.get('USERNAME', '')}".strip("\\") or getpass.getuser()
    cache_dir: Path | None = None
    last_error = "all short per-user cache names are already in use"
    for candidate in cache_candidates:
        marker = candidate / ".lingbot_map2_cache"
        if candidate.exists():
            if candidate.is_symlink() or getattr(candidate, "is_junction", lambda: False)():
                continue
            if marker.is_file():
                try:
                    if marker.read_text(encoding="utf-8") == identity:
                        cache_dir = candidate
                        break
                except OSError:
                    pass
            continue
        try:
            candidate.mkdir()
            # Create an owner-protected cache before FlashInfer imports it.
            acl = subprocess.run(
                [
                    str(icacls), str(candidate), "/inheritance:r", "/grant:r",
                    f"{account}:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F", "*S-1-5-32-544:(OI)(CI)F",
                ], capture_output=True, text=True, check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if acl.returncode != 0:
                last_error = (acl.stderr or acl.stdout).strip() or f"icacls exited with {acl.returncode}"
                candidate.rmdir()
                continue
            marker.write_text(identity, encoding="utf-8")
            cache_dir = candidate
            break
        except OSError as exc:
            last_error = str(exc)
            try:
                if candidate.exists() and not any(candidate.iterdir()):
                    candidate.rmdir()
            except OSError:
                pass
    if cache_dir is None:
        raise RuntimeError(
            f"Could not create a private FlashInfer cache shorter than 260 characters on {drive}: {last_error}. "
            "Check system-drive permissions and retry."
        )

    # Set this before importing LingBot or FlashInfer.
    os.environ["FLASHINFER_CACHE_DIR"] = str(cache_dir)
    progress(0.192, "Preparing FlashInfer's short Windows JIT workspace...")
    try:
        flashinfer_env = importlib.import_module("flashinfer.jit.env")
    except Exception as exc:
        raise RuntimeError(
            f"Could not initialize FlashInfer in the plugin environment: {type(exc).__name__}: {exc}. "
            "Use Install / Repair Dependencies, then restart LichtFeld Studio."
        ) from exc

    # Keep the version and GPU architecture in one compact tag. FlashInfer
    # repeats long kernel configuration names in both the output directory and
    # the dependency filename, so even the former short layout left some paths
    # at 261 characters on Windows. Put object files directly in this tagged
    # workspace and generated source in its one-letter child directory.
    old_cache = Path(flashinfer_env.FLASHINFER_CACHE_DIR)
    old_cubin = Path(flashinfer_env.FLASHINFER_CUBIN_DIR)
    architecture = Path(flashinfer_env.FLASHINFER_WORKSPACE_DIR).name
    version_tag = hashlib.sha256(
        f"{flashinfer_env.flashinfer_version}:{architecture}".encode("utf-8")
    ).hexdigest()[:4]
    workspace = cache_dir / version_tag
    jit_dir = workspace
    generated_dir = workspace / "g"
    workspace.mkdir(parents=True, exist_ok=True)
    jit_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)
    flashinfer_env.FLASHINFER_CACHE_DIR = cache_dir
    flashinfer_env.FLASHINFER_WORKSPACE_DIR = workspace
    flashinfer_env.FLASHINFER_JIT_DIR = jit_dir
    flashinfer_env.FLASHINFER_GEN_SRC_DIR = generated_dir
    try:
        cubin_relative = old_cubin.relative_to(old_cache)
    except ValueError:
        cubin_relative = None
    if cubin_relative is not None:
        flashinfer_env.FLASHINFER_CUBIN_DIR = cache_dir / cubin_relative
    progress(0.199, f"Using private short FlashInfer cache: {cache_dir} ({version_tag}/{architecture})")
    return cache_dir


def run_streaming(
    frame_paths: list[Path],
    *,
    model_source: str,
    checkpoint: str,
    config: str,
    offline: bool,
    keyframe_interval: int,
    cancel: threading.Event,
    progress: Progress,
) -> tuple[list[dict[str, np.ndarray]], int, int]:
    """Run inference and return CPU-only per-frame records after GPU cleanup."""
    _require_numpy()
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is missing in this plugin environment. Install a CUDA build that matches the host GPU.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("LingBot-Map 2 requires a CUDA GPU. CUDA is not available to this plugin environment.")
    if torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("LingBot-Map 2 requires native BF16 support on CUDA device 0.")
    from .installer import LOW_FREE_VRAM_GIB, MINIMUM_REPORTED_VRAM_GIB, MINIMUM_VRAM_GIB
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    total_gib = total_bytes / (1024 ** 3)
    free_gib = free_bytes / (1024 ** 3)
    if total_gib < MINIMUM_REPORTED_VRAM_GIB:
        raise RuntimeError(
            f"GPU 0 has {total_gib:.1f} GiB VRAM, below this plugin's conservative {MINIMUM_VRAM_GIB:.0f} GiB safety floor. "
            "The upstream project does not publish a minimum, so this is a plugin compatibility guardrail."
        )
    if free_gib < LOW_FREE_VRAM_GIB:
        progress(0.18, f"Warning: only {free_gib:.1f} GiB VRAM is free of {total_gib:.1f} GiB; close other GPU workloads if inference runs out of memory.")
    else:
        progress(0.18, f"CUDA hardware ready: {torch.cuda.get_device_name(0)}, {total_gib:.1f} GiB VRAM, {free_gib:.1f} GiB free, BF16 supported.")
    _prepare_msvc_environment(progress)
    _prepare_flashinfer_cache(progress)
    try:
        from lingbot_map2 import GCRStream, load_model
        from lingbot_map2.utils.load_fn import exact_keyframe_ids
    except ImportError as exc:
        raise RuntimeError("Could not import lingbot_map2. Install Robbyant's LingBot-Map 2 repository into the plugin environment.") from exc

    model = None
    stream = None
    records: list[dict[str, np.ndarray]] = []
    processed_width = processed_height = 0
    try:
        input_width, input_height = _model_input_size(frame_paths)
        progress(0.20, f"LingBot input {input_width} × {input_height}, fitted to the source aspect ratio.")
        progress(0.205, "Loading LingBot-Map model. On the first run, downloading about 4.5 GiB of weights may take time...")
        if checkpoint:
            if not Path(checkpoint).expanduser().is_file():
                raise FileNotFoundError(f"Local checkpoint not found: {checkpoint}")
            if not config or not Path(config).expanduser().is_file():
                raise FileNotFoundError("A local config JSON is required with a local checkpoint.")
            model = load_model(
                str(Path(checkpoint).expanduser()),
                config=str(Path(config).expanduser()),
                device="cuda:0",
                width=input_width,
                height=input_height,
                depth=True,
                compile=False,
            )
        else:
            model = GCRStream.from_pretrained(
                model_source, local_files_only=offline, width=input_width, height=input_height,
            ).to("cuda:0").eval()
        progress(0.23, "Model loaded. Initializing streaming inference...")
        processed_width = int(getattr(model, "width", 0))
        processed_height = int(getattr(model, "height", 0))
        if processed_width <= 0 or processed_height <= 0:
            cfg = getattr(model, "config", None)
            processed_width = int(getattr(cfg, "width", 512))
            processed_height = int(getattr(cfg, "height", 288))
        prefix = int(getattr(getattr(model, "config", None), "scale_frames", 8))
        if len(frame_paths) < prefix:
            raise ValueError(f"This checkpoint needs at least {prefix} initialization frames; found {len(frame_paths)}.")
        if keyframe_interval < 0:
            raise ValueError("Use 0 for automatic keyframes or choose a positive interval.")
        capacity = int(getattr(getattr(model, "config", None), "max_frames", len(frame_paths)))
        if keyframe_interval:
            retained = set(range(prefix))
            retained.update(range(prefix, len(frame_paths), keyframe_interval))
        else:
            retained = set(exact_keyframe_ids(len(frame_paths), prefix=prefix, num_keyframes=min(capacity, 320)))
        required = len(retained) + int(len(frame_paths) - 1 not in retained)
        if capacity < required:
            raise ValueError(
                f"This run needs {required} LingBot cache frames but the checkpoint capacity is {capacity}. "
                "Increase the persistent keyframe interval or lower the maximum input frame count."
            )
        progress(0.233, f"Reconstructing {len(frame_paths):,} frames with {len(retained):,} persistent keyframes.")
        stream = model.create_stream()  # CPU NumPy outputs keep host VRAM available.
        written = 0
        for raw_index, frame_path in enumerate(frame_paths):
            if cancel.is_set():
                raise InterruptedError("Cancelled between streaming frames")
            persistent = raw_index in retained
            if raw_index == 0:
                progress(0.235, "Starting first streaming frame. FlashInfer may compile its CUDA kernel on the first run...")
            prediction = stream.online(str(frame_path), persistent=persistent)
            if prediction is None:
                continue
            poses = _numpy(prediction["poses_c2w"])
            intrinsics = _numpy(prediction["intrinsics"])
            depth = _numpy(prediction["depth"])
            confidence = _numpy(prediction["depth_conf"])
            count = len(poses)
            expected = prefix if written == 0 else 1
            if count != expected or written + count != raw_index + 1:
                raise RuntimeError("LingBot prediction coverage did not match input frame order")
            for offset in range(count):
                records.append({
                    "pose": poses[offset].copy(),
                    "intrinsics": intrinsics[offset].copy(),
                    "depth": depth[offset].copy(),
                    "confidence": confidence[offset].copy(),
                })
            written += count
            progress(0.2 + 0.65 * written / len(frame_paths), f"Reconstructing frames {written}/{len(frame_paths)}")
        if written != len(frame_paths):
            raise RuntimeError(f"Incomplete reconstruction: {written} of {len(frame_paths)} frames produced predictions")
    finally:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass
        del stream
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass
        del model
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
    return records, processed_width, processed_height
