"""Background installation of the plugin's isolated Windows dependencies."""

from __future__ import annotations

import os
import csv
import io
import importlib
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

import lichtfeld as lf


GIB = 1024**3
ESTIMATED_ENV_GIB = 12.0
MODEL_WEIGHTS_GIB = 4.5
RECOMMENDED_FREE_GIB = 20.0
MINIMUM_VRAM_GIB = 8.0  # Nominal board capacity, not a published upstream minimum.
MINIMUM_REPORTED_VRAM_GIB = 7.75  # Allow for memory reserved by the driver on 8 GiB cards.
LOW_FREE_VRAM_GIB = 6.0
LINGBOT_REVISION = "6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf"
LINGBOT_ARCHIVE_URL = f"https://github.com/Robbyant/lingbot-map-v2/archive/{LINGBOT_REVISION}.zip"
Progress = Callable[[float, str], None]
_added_site_packages: str | None = None


class DependencyCheckError(RuntimeError):
    """Keep the failure summary and full subprocess output for different audiences."""

    def __init__(self, summary: str, details: str) -> None:
        super().__init__(f"{summary}\n{details}" if details else summary)
        self.summary = summary


def hardware_report() -> dict[str, object]:
    """Check for usable NVIDIA hardware without importing PyTorch."""
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi and os.name == "nt":
        candidates = (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        )
        nvidia_smi = next((str(path) for path in candidates if path.is_file()), None)
    base: dict[str, object] = {
        "detected": False,
        "supported": None,
        "name": "Unknown",
        "total_vram_gib": None,
        "free_vram_gib": None,
        "compute_capability": None,
        "bf16": None,
        "message": "Hardware could not be queried. PyTorch will verify CUDA and BF16 before inference.",
    }
    if not nvidia_smi:
        if os.name == "nt":
            try:
                import ctypes

                driver = ctypes.WinDLL("nvcuda.dll", winmode=0x00000800)  # Search System32 only.
                if driver.cuInit(0) == 100:  # CUDA_ERROR_NO_DEVICE
                    base.update(supported=False, message="The CUDA driver found no NVIDIA GPU.")
            except OSError:
                base.update(
                    supported=False,
                    message="The NVIDIA CUDA driver is missing or cannot load. Install a working NVIDIA driver for a compatible GPU.",
                )
        return base
    try:
        result = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=5,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        base["message"] = f"Could not query NVIDIA hardware: {exc}"
        return base
    if result.returncode != 0:
        details = (result.stderr or result.stdout).strip()
        if "no devices were found" in details.lower():
            base.update(supported=False, message="The NVIDIA driver found no usable GPU.")
        else:
            base["message"] = f"NVIDIA hardware check unavailable. {details}"
        return base

    rows = list(csv.reader(io.StringIO(result.stdout), skipinitialspace=True))
    if not rows or len(rows[0]) < 3:
        base["message"] = "NVIDIA hardware was found, but the driver did not return GPU memory details."
        return base
    # The driver inventory is not necessarily ordered like CUDA or filtered by
    # CUDA_VISIBLE_DEVICES. Block installation only if every reported GPU fails.
    reports = [_gpu_report(row) for row in rows if len(row) >= 3]
    if not reports:
        return base
    report = next((item for item in reports if item["supported"] is True), None)
    if report is None:
        report = next((item for item in reports if item["supported"] is None), reports[0])
    return base | report


def _gpu_report(row: list[str]) -> dict[str, object]:
    report: dict[str, object] = {
        "detected": True,
        "supported": None,
        "name": row[0].strip(),
        "message": "NVIDIA GPU found. Its VRAM details are unavailable.",
    }
    try:
        total_gib = float(row[1].strip()) / 1024.0
    except ValueError:
        total_gib = None
    try:
        free_gib = float(row[2].strip()) / 1024.0
    except ValueError:
        free_gib = None
    try:
        capability = float(row[3].strip())
    except (IndexError, ValueError):
        capability = None
    bf16 = capability >= 8.0 if capability is not None else None
    supported: bool | None = None
    reasons: list[str] = []
    if total_gib is not None and total_gib < MINIMUM_REPORTED_VRAM_GIB:
        supported = False
        reasons.append(f"below the plugin's {MINIMUM_VRAM_GIB:.0f} GiB safety floor")
    if bf16 is False:
        supported = False
        reasons.append("the GPU does not advertise BF16 support")
    elif bf16 is True and total_gib is not None and total_gib >= MINIMUM_REPORTED_VRAM_GIB:
        supported = True
    if free_gib is not None and free_gib < LOW_FREE_VRAM_GIB:
        reasons.append(f"only {free_gib:.1f} GiB VRAM is currently free")
    if supported is True and not reasons:
        message = "Meets the detected CUDA, BF16 and VRAM checks."
    elif supported is True:
        message = "; ".join(reasons)
    elif supported is False:
        message = "Cannot run LingBot-Map: " + "; ".join(reasons) + "."
    else:
        message = "GPU found. PyTorch will verify its CUDA support, BF16 and available VRAM."
    report.update({
        "supported": supported,
        "total_vram_gib": total_gib,
        "free_vram_gib": free_gib,
        "compute_capability": capability,
        "bf16": bf16,
        "message": message,
    })
    return report


def _plugin_root() -> Path:
    return Path(__file__).resolve().parent


def _python_in_venv() -> Path:
    root = _plugin_root() / ".venv"
    if os.name == "nt":
        return root / "Scripts" / "python.exe"
    return root / "bin" / "python"


def activate_plugin_environment() -> None:
    """Expose a venv created after LichtFeld loaded the plugin."""
    global _added_site_packages
    root = _plugin_root() / ".venv"
    library = root / "Lib" if os.name == "nt" else root / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    packages = library / "site-packages"
    if not packages.is_dir():
        raise RuntimeError("The plugin's site-packages folder is missing after installation.")
    entry = str(packages)
    if entry not in sys.path:
        sys.path.insert(0, entry)
        _added_site_packages = entry
    importlib.invalidate_caches()


def deactivate_plugin_environment() -> None:
    """Remove only the path added by the plugin after installation."""
    global _added_site_packages
    if _added_site_packages in sys.path:
        sys.path.remove(_added_site_packages)
    _added_site_packages = None


def _free_bytes(path: Path) -> int:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return shutil.disk_usage(candidate).free


def storage_report(output_path: str = "") -> dict[str, object]:
    """Return live free space for package, model-cache and dataset volumes."""
    plugin_root = _plugin_root()
    cache_env = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE") or os.environ.get("HF_HOME")
    cache_path = Path(cache_env).expanduser() if cache_env else Path.home() / ".cache" / "huggingface"
    output = Path(output_path).expanduser() if output_path else plugin_root
    package_free = _free_bytes(plugin_root)
    cache_free = _free_bytes(cache_path)
    output_free = _free_bytes(output)
    return {
        "package_free_gib": package_free / GIB,
        "cache_free_gib": cache_free / GIB,
        "output_free_gib": output_free / GIB,
        "package_sufficient": package_free >= ESTIMATED_ENV_GIB * GIB,
        "cache_sufficient": cache_free >= MODEL_WEIGHTS_GIB * GIB,
        "output_sufficient": output_free >= 2 * GIB,
        "estimated_env_gib": ESTIMATED_ENV_GIB,
        "model_weights_gib": MODEL_WEIGHTS_GIB,
        "recommended_free_gib": RECOMMENDED_FREE_GIB,
    }


def _emit(progress: Progress, fraction: float, message: str) -> None:
    progress(fraction, message)


def _run(
    command: list[str],
    *,
    cwd: Path,
    cancel: threading.Event,
    progress: Progress,
    fraction: float,
    stage: str,
) -> None:
    """Run a command without a shell and stream output while allowing cancel."""
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def collect() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    reader = threading.Thread(target=collect, name="lingbot-installer-output", daemon=True)
    reader.start()
    latest = ""
    finished_reading = False
    while process.poll() is None or not finished_reading:
        if cancel.is_set() and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
        try:
            item = lines.get(timeout=0.15)
        except queue.Empty:
            continue
        if item is None:
            finished_reading = True
        elif item:
            latest = item[-240:]
            _emit(progress, fraction, f"{stage}: {latest}")
    reader.join(timeout=1)
    if cancel.is_set():
        raise InterruptedError("Dependency installation cancelled")
    if process.returncode:
        raise RuntimeError(f"{stage} failed (exit code {process.returncode}). Last output: {latest or 'no package-manager output'}")


def _uv_executable() -> Path:
    try:
        available = bool(lf.packages.is_uv_available())
        uv_path = Path(lf.packages.uv_path()) if available else None
    except Exception:
        uv_path = None
    if not uv_path or not uv_path.is_file():
        raise RuntimeError("LichtFeld's bundled uv executable is unavailable. Repair the LichtFeld installation or install its uv tool before using this button.")
    return uv_path


def install_dependencies(cancel: threading.Event, progress: Progress) -> None:
    """Install CUDA Torch and LingBot-Map requirements into this plugin's venv."""
    report = hardware_report()
    _emit(progress, 0.01, f"Hardware check for {report['name']}: {report['message']}")
    if report["supported"] is False:
        raise RuntimeError(str(report["message"]))
    if cancel.is_set():
        raise InterruptedError("Dependency installation cancelled")
    root = _plugin_root()
    uv = _uv_executable()
    python = _python_in_venv()
    if not python.is_file():
        try:
            host_python = str(lf.packages.embedded_python_path())
        except Exception:
            host_python = ""
        if not host_python or not Path(host_python).is_file():
            raise RuntimeError("This plugin has no .venv and LichtFeld did not expose its embedded Python path. Run 'LichtFeld-Studio plugin create lingbot_map2_sfm' or repair plugin environments, then retry.")
        _emit(progress, 0.02, "Creating the isolated plugin Python environment...")
        _run([str(uv), "venv", str(root / ".venv"), "--python", host_python, "--no-managed-python", "--no-python-downloads"], cwd=root, cancel=cancel, progress=progress, fraction=0.03, stage="Create plugin environment")
    version = subprocess.run([str(python), "--version"], capture_output=True, text=True, check=False)
    if version.returncode:
        raise RuntimeError(f"Could not run this plugin's Python environment: {version.stderr.strip()}")
    version_text = (version.stdout or version.stderr).strip()
    digits = version_text.rsplit(" ", 1)[-1].split(".")
    try:
        major, minor = int(digits[0]), int(digits[1])
    except (IndexError, ValueError):
        raise RuntimeError(f"Could not determine plugin Python version from: {version_text}")
    if major != 3 or not 10 <= minor <= 13:
        raise RuntimeError(f"Plugin environment uses {version_text}. LingBot dependencies need Python 3.10 to 3.13; Python 3.11 is the upstream recommendation.")

    if cancel.is_set():
        raise InterruptedError("Dependency installation cancelled")
    _emit(progress, 0.05, "Installing PyTorch 2.8 with CUDA 12.8. This download can take several minutes...")
    _run(
        [str(uv), "pip", "install", "--python", str(python), "--index-url", "https://download.pytorch.org/whl/cu128", "torch==2.8.0"],
        cwd=root, cancel=cancel, progress=progress, fraction=0.1, stage="PyTorch and CUDA runtime",
    )

    if cancel.is_set():
        raise InterruptedError("Dependency installation cancelled")
    _emit(progress, 0.42, "Installing LingBot, FlashInfer, OpenCV, SciPy and model-loading packages...")
    requirements = [
        "numpy", "scipy>=1.11", "Pillow", "opencv-python>=4.8,<5", "einops",
        "flashinfer-python==0.7.6.post1", "huggingface_hub>=0.25", "safetensors>=0.4.3",
    ]
    _run(
        [str(uv), "pip", "install", "--python", str(python), "--index-url", "https://pypi.org/simple", *requirements],
        cwd=root, cancel=cancel, progress=progress, fraction=0.5, stage="LingBot dependencies",
    )

    if cancel.is_set():
        raise InterruptedError("Dependency installation cancelled")
    _emit(progress, 0.78, "Installing LingBot-Map 2 source from Robbyant's repository...")
    _run(
        [str(uv), "pip", "install", "--python", str(python), "--no-deps", LINGBOT_ARCHIVE_URL],
        cwd=root, cancel=cancel, progress=progress, fraction=0.84, stage="LingBot-Map 2 package",
    )

    if cancel.is_set():
        raise InterruptedError("Dependency installation cancelled")
    _emit(progress, 0.96, "Checking imports in the plugin environment...")
    _check_dependencies(python, root, progress)
    if cancel.is_set():
        raise InterruptedError("Dependency installation cancelled")
    _emit(progress, 1.0, f"Dependencies verified. The first reconstruction downloads the model (~{MODEL_WEIGHTS_GIB:.1f} GiB) if needed.")


def _check_dependencies(python: Path, root: Path, progress: Progress) -> None:
    import_check = f"""import runpy, sys
runpy.run_path(sys.argv[1])['load_windows_python_forwarder']()
try:
    import cv2
except (ImportError, OSError) as exc:
    raise SystemExit(f'OpenCV could not load. Check the Python and Windows runtime DLLs. {{type(exc).__name__}}: {{exc}}')
import torch, numpy, scipy, PIL, flashinfer
from lingbot_map2 import GCRStream
if not torch.cuda.is_available():
    raise SystemExit('PyTorch cannot use CUDA. Check that the NVIDIA driver supports the installed CUDA build.')
if torch.cuda.get_device_capability(0)[0] < 8:
    raise SystemExit('CUDA device 0 lacks native BF16. Select a supported NVIDIA GPU.')
if torch.cuda.get_device_properties(0).total_memory < {MINIMUM_REPORTED_VRAM_GIB * GIB:.0f}:
    raise SystemExit('CUDA device 0 is below the plugin VRAM floor. Select a GPU with at least {MINIMUM_VRAM_GIB:g} GiB.')
print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'GPU', torch.cuda.get_device_name(0), 'native BF16 available')
print('flashinfer', flashinfer.__file__)
print('lingbot_map2', GCRStream.__module__)
print('opencv', cv2.__version__)
"""
    check = subprocess.run(
        [str(python), "-X", "utf8", "-c", import_check, str(root / "native_runtime.py")],
        cwd=root, capture_output=True, encoding="utf-8", errors="replace", check=False,
    )
    if check.returncode:
        stderr = check.stderr.strip()
        reason = stderr.splitlines()[-1] if stderr else f"Python exited with code {check.returncode}."
        details = "\n".join(part for part in (check.stdout.strip(), stderr) if part)
        raise DependencyCheckError(f"Dependency check failed. {reason}", details)
    for line in check.stdout.splitlines():
        _emit(progress, 0.99, line)
