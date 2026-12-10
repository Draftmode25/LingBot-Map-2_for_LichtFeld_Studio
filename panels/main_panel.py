"""Panel for creating or opening a LingBot-Map dataset."""

from __future__ import annotations

import importlib
import re
import threading
from collections.abc import Callable
from html import escape
from pathlib import Path
from time import monotonic
from typing import Any

import lichtfeld as lf

from ..colmap import DEPTH_MARKER, GEOMETRY_PRESETS
from ..extraction import AUTO_FRAME_LIMIT
from ..installer import (
    DependencyCheckError,
    ESTIMATED_ENV_GIB,
    LOW_FREE_VRAM_GIB,
    LINGBOT_REVISION,
    MINIMUM_VRAM_GIB,
    MODEL_WEIGHTS_GIB,
    RECOMMENDED_FREE_GIB,
    activate_plugin_environment,
    deactivate_plugin_environment,
    hardware_report,
    install_dependencies,
    storage_report,
)
from ..pipeline import Progress, is_link, partial_output_files, run_pipeline


DEFAULT_MODEL = "robbyant/lingbot-map-v2-base-streaming"
MIN_POINT_SIZE = 0.001
MIN_FRUSTUM_SCALE = 0.01
TABS = ("Reconstruct", "Open Dataset", "Setup")
PACKAGES = {
    "torch": "PyTorch",
    "lingbot_map2": "LingBot-Map 2",
    "numpy": "NumPy",
    "scipy": "SciPy",
    "PIL": "Pillow",
    "flashinfer": "FlashInfer",
    "cv2": "OpenCV",
}
DEPTH_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
CC_LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/legalcode.en"
LINGBOT_NOTICES_URL = (
    f"https://github.com/Robbyant/lingbot-map-v2/blob/{LINGBOT_REVISION}/LICENSES/THIRD_PARTY.md"
)


def _generated_dataset(path: Path) -> bool:
    sparse = path / "sparse" / "0"
    return (path / "images").is_dir() and all(
        (sparse / name).is_file() for name in ("cameras.txt", "images.txt", "points3D.txt")
    )


def _dataset_root(path: Path) -> Path:
    """Accept the dataset root or a common COLMAP folder selected inside it."""
    if path.name.lower() == "0" and path.parent.name.lower() == "sparse":
        return path.parent.parent
    if path.name.lower() in {"images", "sparse"}:
        parent = path.parent
        if any((parent / folder / name).is_file()
               for folder in (Path(), Path("sparse"), Path("sparse/0"))
               for name in ("cameras.txt", "cameras.bin")):
            return parent
    return path


def _output_path(source: str, use_images: bool, parent: Path, fresh: bool) -> Path:
    path = Path(source)
    name = path.name if use_images else path.stem
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "reconstruction"
    if Path(name).is_reserved():
        name = "_" + name
    index = 1
    while True:
        candidate = parent / (name if index == 1 else f"{name}_{index:02d}")
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        if not fresh and _generated_dataset(candidate):
            return candidate
        if not fresh and candidate.is_dir() and not is_link(candidate):
            try:
                partial_output_files(candidate)
            except (OSError, ValueError):
                pass
            else:
                return candidate
        index += 1


def _short_message(message: str) -> str:
    line = " ".join(message.split())
    return line if len(line) <= 180 else line[:177] + "..."


def _error_message(exc: Exception) -> str:
    if isinstance(exc, DependencyCheckError):
        return _short_message(exc.summary)
    message = str(exc).strip() or type(exc).__name__
    if "Ninja build failed" in message:
        return "FlashInfer could not build a CUDA kernel. See the LichtFeld log for the compiler error."
    if "out of memory" in message.lower():
        return "CUDA ran out of memory. Close other GPU apps or use fewer frames and a larger keyframe interval."
    return _short_message(message)


class LingBotMapPanel(lf.ui.Panel):
    id = "lingbot_map2_sfm.panel"
    label = "LingBot-Map 2"
    order = 80
    template = "rmlui/im_mode_panel.rml"
    style = """
        #lingbot-navigation {
            display: flex;
            gap: 8dp;
            width: 100%;
            margin-bottom: 4dp;
        }
        #lingbot-navigation.compact { display: none; }
        #lingbot-navigation button { white-space: nowrap; }
        #im-root .setting-row > .prop-label {
            width: 84dp;
            min-width: 0;
            max-width: 224dp;
            white-space: normal;
            word-break: break-word;
            overflow: visible;
            text-overflow: clip;
            line-height: 16dp;
        }
        #im-root.labels-medium .setting-row > .prop-label { width: 132dp; }
        #im-root.labels-large .setting-row > .prop-label { width: 176dp; }
        #im-root.labels-wide .setting-row > .prop-label { width: 224dp; }
        #im-root .btn--success {
            text-align: center;
            line-height: 20dp;
            padding: 3dp 12dp;
            white-space: normal;
        }
    """
    update_policy = "interval"
    update_interval_ms = 250

    _active_panel: "LingBotMapPanel | None" = None

    def __init__(self) -> None:
        self.tab = "Reconstruct"
        self._form_root = None
        self._navigation = None
        self._tab_buttons: dict[str, Any] = {}
        self.video_path = ""
        self.image_dir = ""
        self.output_dir = str(Path.home() / "LingBotMap2_Output")
        self.dataset_path = ""
        self.use_image_dir = False
        self.force_new_dataset = False
        self.model_source = DEFAULT_MODEL
        self.local_checkpoint = ""
        self.local_config = ""
        self.offline = False
        self.fps = 3.0
        self.blur_filter = False
        self.blur_threshold = 50.0
        self.auto_frame_count = True
        self.max_frames = AUTO_FRAME_LIMIT
        self.keyframe_interval = 0
        self.point_budget = 100_000
        self.conf_threshold = 1.5
        self.geometry_preset = 0
        self.write_depth_maps = True
        self.use_normals = True
        self.auto_level = True
        self.use_existing_depth = True

        self._lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._cancel = threading.Event()
        self._job = ""
        self._status = ""
        self._progress = 0.0
        self._job_started_at = 0.0
        self._job_elapsed: float | None = None
        self._failed = False
        self._pending_error: str | None = None
        self._finished_dataset: tuple[Path, bool, bool] | None = None
        self._pending_viewport: tuple[Path, int] | None = None
        self._viewport_subscription: int | None = None

        self._dependencies_cache: tuple[str, ...] | None = None
        self._hardware: dict[str, object] | None = None
        self._hardware_thread: threading.Thread | None = None
        self._storage: dict[str, object] | None = None
        self._storage_checked_at = 0.0
        self._recent_datasets: list[Path] = []
        LingBotMapPanel._active_panel = self

    def on_mount(self, doc: Any) -> None:
        root = doc.get_element_by_id("im-root")
        if root is None:
            return
        self._form_root = root
        parent = root.parent()
        if parent is None:
            return
        navigation = parent.insert_before("div", root)
        if navigation is None:
            return
        navigation.set_id("lingbot-navigation")
        navigation.set_class("compact", True)
        self._navigation = navigation
        for tab in TABS:
            button = navigation.append_child("button")
            button.set_class("btn", True)
            button.set_text(tab)
            button.add_event_listener("click", lambda _event, name=tab: self._select_tab(name))
            self._tab_buttons[tab] = button
        self._sync_tab_buttons()

    def on_unmount(self, _doc: Any) -> None:
        self._tab_buttons.clear()
        self._navigation = None
        self._form_root = None

    @classmethod
    def shutdown(cls) -> None:
        panel = cls._active_panel
        if panel is not None:
            with panel._lock:
                panel._cancel.set()
                deactivate_plugin_environment()
            panel._clear_import_viewport()
            cls._active_panel = None

    def _status_changed(self, message: str, *, failed: bool = False) -> None:
        with self._lock:
            self._status = message
            self._failed = failed

    def _missing_dependencies(self) -> tuple[str, ...]:
        if self._dependencies_cache is not None:
            return self._dependencies_cache
        importlib.invalidate_caches()
        missing = [name for module, name in PACKAGES.items() if importlib.util.find_spec(module) is None]
        if "OpenCV" not in missing:
            try:
                importlib.import_module("cv2")
            except (ImportError, OSError) as exc:
                missing.append("OpenCV")
                lf.log.warn(f"LingBot-Map could not load OpenCV: {exc}")
        self._dependencies_cache = tuple(missing)
        return self._dependencies_cache

    def _busy(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _begin_stage(self, name: str) -> None:
        with self._lock:
            self._job = name
            self._status = "Starting " + name.lower() + "..."
            self._progress = 0.0
            self._failed = False
            self._job_started_at = monotonic()
            self._job_elapsed = None

    def _start_job(self, name: str, work: Callable[[Progress], None]) -> None:
        self._cancel.clear()
        self._begin_stage(name)

        def progress(fraction: float, message: str) -> None:
            with self._lock:
                self._progress = max(self._progress, min(1.0, fraction))
                self._status = _short_message(message)

        def worker() -> None:
            try:
                work(progress)
            except InterruptedError:
                self._status_changed(f"{self._job} cancelled.")
            except Exception as exc:
                with self._lock:
                    self._pending_error = f"LingBot-Map {self._job.lower()} failed: {type(exc).__name__}: {exc}"
                    self._status = _error_message(exc)
                    self._failed = True
            finally:
                with self._lock:
                    self._job_elapsed = monotonic() - self._job_started_at

        self._worker = threading.Thread(target=worker, name=f"lingbot-{name.lower()}", daemon=True)
        self._worker.start()

    def _training_active(self) -> bool:
        state = str(lf.trainer_state()).lower()
        return state in {"training", "running", "paused", "starting", "stopping", "initializing"}

    def _start_reconstruction(self) -> None:
        if self._busy():
            return
        source = (self.image_dir if self.use_image_dir else self.video_path).strip()
        output = self.output_dir.strip()
        if not source or not output:
            self._status_changed("Choose your input and an output folder.", failed=True)
            return
        try:
            source_path = Path(source).expanduser()
            if not (source_path.is_dir() if self.use_image_dir else source_path.is_file()):
                self._status_changed("The source folder or video could not be found.", failed=True)
                return
            destination = _output_path(source, self.use_image_dir, Path(output).expanduser(), self.force_new_dataset)
        except (OSError, ValueError, RuntimeError) as exc:
            self._status_changed(f"Check the source and output paths. {_error_message(exc)}", failed=True)
            return
        if _generated_dataset(destination):
            self._open_dataset(destination, use_depth=self.write_depth_maps, use_normals=self.use_normals)
            return
        if self._training_active():
            self._status_changed("Stop training before starting reconstruction.", failed=True)
            return
        if not self.auto_frame_count and self.max_frames < 8:
            self._status_changed("Set Maximum frames to at least 8 or turn on automatic frame count.", failed=True)
            return
        if self._hardware and self._hardware.get("supported") is False:
            self._status_changed(str(self._hardware["message"]), failed=True)
            return
        needs_install = bool(self._missing_dependencies())
        if needs_install and not self._check_install_storage():
            return

        settings = {
            "input_path": source,
            "input_is_images": self.use_image_dir,
            "output_dir": str(destination),
            "model_source": self.model_source.strip() or DEFAULT_MODEL,
            "checkpoint": self.local_checkpoint.strip(),
            "config": self.local_config.strip(),
            "offline": self.offline,
            "fps": self.fps,
            "blur_filter": self.blur_filter,
            "blur_threshold": self.blur_threshold,
            "max_frames": 0 if self.auto_frame_count else self.max_frames,
            "keyframe_interval": self.keyframe_interval,
            "point_budget": self.point_budget,
            "conf_threshold": self.conf_threshold,
            "geometry_preset": GEOMETRY_PRESETS[self.geometry_preset],
            "write_depth_maps": self.write_depth_maps,
            "auto_level": self.auto_level,
        }

        use_depth = self.write_depth_maps
        use_normals = self.use_normals

        def reconstruct(progress: Progress) -> None:
            if needs_install:
                self._install_for_session(progress)
                if self._missing_dependencies():
                    raise RuntimeError("Dependencies are installed on disk. Restart LichtFeld Studio, then try reconstructing again.")
                self._begin_stage("Reconstruction")
                if self._training_active():
                    raise RuntimeError("Stop training before starting reconstruction.")
            dataset = run_pipeline(settings, self._cancel, progress)
            with self._lock:
                self._finished_dataset = (dataset, use_depth, use_normals)
                self._status = "Dataset ready. Opening in LichtFeld..."
                self._progress = 1.0

        self._start_job("Installation" if needs_install else "Reconstruction", reconstruct)

    def _install_for_session(self, progress: Progress) -> None:
        install_dependencies(self._cancel, progress)
        with self._lock:
            if self._cancel.is_set():
                raise InterruptedError("Dependency installation cancelled")
            activate_plugin_environment()
            self._dependencies_cache = None

    def _check_install_storage(self) -> bool:
        if not self._check_storage(force=True):
            self._status_changed("Could not check free disk space.", failed=True)
            return False
        if self._storage and not self._storage["package_sufficient"]:
            self._status_changed(f"Free about {ESTIMATED_ENV_GIB:g} GiB on the plugin drive before installing.", failed=True)
            return False
        return True

    def _start_install(self) -> None:
        if self._busy() or not self._check_install_storage():
            return

        def install(progress: Progress) -> None:
            self._install_for_session(progress)
            self._status_changed("Dependencies verified. Restart LichtFeld Studio if you repaired packages that were already in use.")

        self._start_job("Installation", install)

    def _refresh_hardware(self) -> None:
        if self._hardware_thread and self._hardware_thread.is_alive():
            return

        def probe() -> None:
            try:
                self._hardware = hardware_report()
            except Exception as exc:
                self._hardware = {"message": "Could not check NVIDIA hardware."}
                with self._lock:
                    self._pending_error = f"LingBot-Map hardware check failed: {exc}"

        self._hardware_thread = threading.Thread(target=probe, name="lingbot-hardware-check", daemon=True)
        self._hardware_thread.start()

    def _check_storage(self, *, force: bool = False) -> bool:
        if force or monotonic() - self._storage_checked_at >= 10.0:
            self._storage_checked_at = monotonic()
            try:
                self._storage = storage_report(self.output_dir)
            except OSError:
                self._storage = None
        return self._storage is not None

    def _refresh_datasets(self) -> None:
        try:
            parent = Path(self.output_dir).expanduser()
            self._recent_datasets = sorted(
                (path for path in parent.iterdir() if _generated_dataset(path)),
                key=lambda path: (-path.stat().st_mtime, path.name.casefold()),
            )[:20]
        except OSError:
            self._recent_datasets = []

    def _open_dataset(self, path: str | Path, *, use_depth: bool, use_normals: bool) -> None:
        if not str(path).strip():
            self._status_changed("Choose a dataset folder.", failed=True)
            return
        try:
            dataset = _dataset_root(Path(path).expanduser().resolve())
            validator = getattr(getattr(lf, "io", None), "is_dataset_path", None) or getattr(lf, "is_dataset_path", None)
            valid = validator(str(dataset)) if validator else _generated_dataset(dataset)
            if not valid:
                self._status_changed("Choose the dataset folder that contains the images and camera data.", failed=True)
                return
            if self._training_active():
                self._status_changed("Stop the current training run before opening a dataset.", failed=True)
                return

            depth_detail = self._configure_training_depth(dataset, use_depth)
            normal_detail = self._configure_training_normals(use_normals)
            self._watch_import_viewport(dataset)
            lf.load_file(str(dataset), is_dataset=True)
            self.dataset_path = str(dataset)
            self._status_changed(" ".join(part for part in (f"Opening {dataset.name} in LichtFeld.", depth_detail, normal_detail) if part))
            lf.log.info(f"LingBot-Map requested dataset import: {dataset}")
        except Exception as exc:
            self._clear_import_viewport()
            self._status_changed(f"Could not open dataset. {_error_message(exc)}", failed=True)
            lf.log.error(f"LingBot-Map could not open dataset {path}: {exc}")

    def _watch_import_viewport(self, dataset: Path) -> None:
        self._clear_import_viewport()
        generation = getattr(lf, "get_scene_generation", None)
        if generation is None:
            return
        self._pending_viewport = (dataset, generation())
        try:
            self._viewport_subscription = lf.ui.store.subscribe("import_overlay_state", self._import_state_changed)
        except (AttributeError, RuntimeError, ValueError):
            # Older hosts can still apply the settings on the next panel draw.
            pass

    def _clear_import_viewport(self) -> None:
        subscription = self._viewport_subscription
        self._viewport_subscription = None
        self._pending_viewport = None
        if subscription is not None:
            lf.ui.store.unsubscribe(subscription)

    def _import_state_changed(self, state: dict[str, Any]) -> None:
        pending = self._pending_viewport
        if pending is None or state["active"] or state["path"] != pending[0].name:
            return
        if state["success"] and state["progress"] >= 1.0:
            self._apply_import_viewport()
        elif state["error"]:
            self._clear_import_viewport()

    def _apply_import_viewport(self) -> None:
        if self._pending_viewport is None:
            return
        dataset, previous_generation = self._pending_viewport
        try:
            if lf.get_scene_generation() == previous_generation:
                return
            current = lf.dataset_params().data_path
            if not current or Path(current).resolve() != dataset:
                self._clear_import_viewport()
                return
            # LichtFeld resets the point size when it finishes dataset import.
            # Adjust the new scene only after that reset has happened.
            settings = lf.get_render_settings()
            if settings is None:
                return
            settings.voxel_size = MIN_POINT_SIZE
            settings.camera_frustum_scale = MIN_FRUSTUM_SCALE
        except Exception as exc:
            lf.log.warn(f"LingBot-Map could not adjust the imported dataset's viewport: {exc}")
        self._clear_import_viewport()

    def _configure_training_depth(self, dataset: Path, use_depth: bool) -> str:
        lingbot_depth = (dataset / "depths" / DEPTH_MARKER).is_file()
        has_depth = any(
            file.is_file() and file.suffix.lower() in DEPTH_EXTENSIONS
            for folder in (dataset / "depths", dataset / "depth") if folder.is_dir()
            for file in folder.rglob("*")
        )
        if not has_depth and not _generated_dataset(dataset):
            return ""
        try:
            optimization = lf.optimization_params()
            if not hasattr(optimization, "use_depth_loss"):
                return "This LichtFeld build lacks depth training support." if has_depth and use_depth else ""
            if lingbot_depth and use_depth and has_depth:
                if hasattr(optimization, "depth_loss_mode"):
                    optimization.depth_loss_mode = "ssi-depth"
                if hasattr(optimization, "depth_auto_generate"):
                    optimization.depth_auto_generate = False
            optimization.use_depth_loss = use_depth and has_depth
            if use_depth and has_depth:
                if getattr(optimization, "depth_loss_weight", 1.0) <= 0:
                    return "Set Depth Loss Weight above zero to use the depth maps."
                return "Depth supervision enabled."
        except Exception as exc:
            lf.log.warn(f"LingBot-Map could not configure depth supervision: {exc}")
            return "Check Use Depth Loss in the training settings." if has_depth and use_depth else ""
        return ""

    def _configure_training_normals(self, enabled: bool) -> str:
        try:
            optimization = lf.optimization_params()
            if not hasattr(optimization, "normal_auto_generate") or not hasattr(optimization, "use_normal_loss"):
                return "This LichtFeld build lacks automatic normals." if enabled else ""
            optimization.normal_auto_generate = enabled
            if enabled and optimization.normal_loss_weight <= 0:
                optimization.normal_loss_weight = 0.005  # LichtFeld's default normal loss weight.
            optimization.use_normal_loss = enabled
        except Exception as exc:
            lf.log.warn(f"LingBot-Map could not configure normal supervision: {exc}")
            return "Check normal supervision in the training settings." if enabled else ""
        return "Missing normals will be generated at training start." if enabled else ""

    @staticmethod
    def _tooltip(ui: Any, message: str) -> None:
        if hasattr(ui, "set_tooltip"):
            ui.set_tooltip(message)

    @staticmethod
    def _button(ui: Any, label: str, style: str = "secondary", *, full_width: bool = False) -> bool:
        styled = getattr(ui, "button_styled", None)
        if full_width:
            size = (-1.0, 0.0)
            return styled(label, style, size) if styled else ui.button(label, size)
        return styled(label, style) if styled else ui.button(label)

    def _select_tab(self, tab: str) -> None:
        if tab == self.tab:
            return
        self.tab = tab
        self._sync_tab_buttons()
        if tab == "Open Dataset":
            self._refresh_datasets()
        elif tab == "Setup":
            self._refresh_hardware()

    def _sync_tab_buttons(self) -> None:
        # Update existing elements so selection and keyboard focus survive clicks.
        for name, button in self._tab_buttons.items():
            active = name == self.tab
            button.set_class("btn--primary", active)
            button.set_class("btn--secondary", not active)
            button.set_attribute("aria-pressed", "true" if active else "false")

    def _draw_section_picker(self, ui: Any) -> None:
        available = getattr(ui, "get_content_region_avail", lambda: (0.0, 0.0))
        line_height = getattr(ui, "get_text_line_height", lambda: 0.0)
        width = available()[0]
        if self._form_root is not None:
            dpi = getattr(ui, "get_dpi_scale", lambda: 1.0)()
            label_width = width / (dpi or 1.0)
            self._form_root.set_class("labels-medium", 244 <= label_width < 350)
            self._form_root.set_class("labels-large", 350 <= label_width < 450)
            self._form_root.set_class("labels-wide", label_width >= 450)
        compact = width < max(320.0, 22 * line_height())
        if self._navigation is not None:
            self._navigation.set_class("compact", compact)
        if compact or self._navigation is None:
            changed, index = ui.combo("Section", TABS.index(self.tab), list(TABS))
            if changed and 0 <= index < len(TABS):
                self._select_tab(TABS[index])

    def _draw_reconstruct(self, ui: Any) -> None:
        ui.heading("Source and output")
        _, kind = ui.combo("Source", int(self.use_image_dir), ["Video", "Image folder"])
        self.use_image_dir = kind == 1
        if self.use_image_dir:
            _, self.image_dir = ui.path_input("Image folder", self.image_dir, folder_mode=True)
        else:
            _, self.video_path = ui.path_input("Video file", self.video_path, folder_mode=False)
        changed, self.output_dir = ui.path_input("Output folder", self.output_dir, folder_mode=True)
        if changed:
            self._storage_checked_at = 0.0
        self._tooltip(ui, "Each source gets a dataset subfolder here. By default, opening the same source reuses its completed dataset.")

        ui.heading("Reconstruction")
        if not self.use_image_dir:
            _, self.fps = ui.input_float("Frames per second", self.fps, 0.25, 1.0, "%.2f")
            self._tooltip(ui, "How often to sample the input video. Lower values use fewer frames.")
        _, self.auto_frame_count = ui.checkbox("Automatic frame count", self.auto_frame_count)
        self._tooltip(ui, f"Uses the selected FPS or all source images, up to {AUTO_FRAME_LIMIT:,} frames spread across the full source.")
        if not self.auto_frame_count:
            _, self.max_frames = ui.input_int("Maximum frames", self.max_frames, 1, 50)
            self._tooltip(ui, "Caps frames across the full source. Use a maximum of at least eight frames.")
        _, self.geometry_preset = ui.combo("Geometry preset", self.geometry_preset, list(GEOMETRY_PRESETS))
        self._tooltip(ui, "Choose how to spread the initial points across accepted depths. Balanced samples evenly. Nearby and Distant favor one part of the view's depth range.")
        _, self.auto_level = ui.checkbox("Auto-level from camera orientation", self.auto_level)
        self._tooltip(ui, "Estimates vertical from the median camera orientation and rotates the cameras and point cloud together.")
        _, self.write_depth_maps = ui.checkbox("Save depth maps for training", self.write_depth_maps)
        self._tooltip(ui, "Exports confidence-filtered depth maps and enables LichtFeld depth supervision on import.")
        self._draw_normal_option(ui)

        if ui.collapsing_header("Advanced settings"):
            self._draw_advanced(ui)

        with ui.row() as row:
            row.enabled = not self._busy()
            if self._button(row, "Extract, Reconstruct & Load", "success", full_width=True):
                self._start_reconstruction()
            self._tooltip(row, "Installs missing dependencies on the first run, including LingBot-Map 2 under CC BY-NC 4.0. Opens the result ready for training.")

    def _draw_advanced(self, ui: Any) -> None:
        _, self.force_new_dataset = ui.checkbox("Create a separate dataset", self.force_new_dataset)
        self._tooltip(ui, "Keep the existing output and generate a new copy. Use this when changing settings or adding depth to an older scan.")
        _, self.blur_filter = ui.checkbox("Skip blurry frames", self.blur_filter)
        if self.blur_filter:
            _, self.blur_threshold = ui.input_float("Sharpness threshold", self.blur_threshold, 1.0, 10.0, "%.1f")
        _, self.keyframe_interval = ui.input_int("Keyframe interval", self.keyframe_interval, 1, 10)
        self._tooltip(ui, "0 automatically keeps up to 320 keyframes. Set a positive interval to control how often a frame stays in LingBot's GPU cache. All sampled frames are reconstructed.")
        _, self.point_budget = ui.input_int("Initial point budget", self.point_budget, 1000, 10_000)
        _, self.conf_threshold = ui.input_float("Depth confidence threshold", self.conf_threshold, 0.1, 0.5, "%.2f")
        self._tooltip(ui, "Lower this to keep more low-confidence depth pixels in the point cloud and depth maps. This can recover some surfaces or add noisy points.")
        ui.spacing()
        _, self.model_source = ui.input_text("Model repo ID", self.model_source)
        _, self.offline = ui.checkbox("Use cached weights only", self.offline)
        _, self.local_checkpoint = ui.path_input("Local checkpoint", self.local_checkpoint, folder_mode=False)
        _, self.local_config = ui.path_input("Local model config", self.local_config, folder_mode=False)
        self._tooltip(ui, "Choose the matching config when using a local checkpoint.")

    def _draw_datasets(self, ui: Any) -> None:
        ui.heading("Open a reconstruction")
        if self._recent_datasets:
            selected = next((i for i, path in enumerate(self._recent_datasets, 1) if str(path) == self.dataset_path), 0)
            choices = ["Choose a saved reconstruction", *[escape(path.name) for path in self._recent_datasets]]
            changed, index = ui.combo("Saved reconstructions", selected, choices)
            if changed and 0 < index <= len(self._recent_datasets):
                self.dataset_path = str(self._recent_datasets[index - 1])
            self._tooltip(ui, "Completed reconstructions in the selected output folder.")
        _, self.dataset_path = ui.path_input("Dataset folder", self.dataset_path, folder_mode=True)
        self._tooltip(ui, "Browse to a dataset folder containing images and camera data, or select a saved reconstruction above.")
        _, self.use_existing_depth = ui.checkbox("Use saved depth maps", self.use_existing_depth)
        self._draw_normal_option(ui)
        with ui.row() as row:
            row.enabled = not self._busy()
            if self._button(row, "Open Dataset", "primary"):
                self._open_dataset(self.dataset_path, use_depth=self.use_existing_depth, use_normals=self.use_normals)

    def _draw_normal_option(self, ui: Any) -> None:
        _, self.use_normals = ui.checkbox("Use normals", self.use_normals)
        self._tooltip(ui, "LichtFeld uses saved normal maps or generates missing maps when you start training.")

    def _draw_setup(self, ui: Any) -> None:
        missing = self._missing_dependencies()
        hardware = self._hardware
        # Keep the sections in fixed containers. Optional details may change
        # when a probe returns, but they cannot displace the buttons.
        with ui.column():
            ui.heading("Dependencies")
            ui.text_wrapped("Missing: " + ", ".join(missing) if missing else "Reconstruction packages are installed.")
            ui.text_wrapped("Install downloads LingBot-Map 2 from Robbyant. Its code and weights are licensed CC BY-NC 4.0.")
            with ui.column():
                self._draw_storage(ui)
            ui.text_wrapped(
                f"Allow up to {ESTIMATED_ENV_GIB:g} GiB for dependencies and about {MODEL_WEIGHTS_GIB:g} GiB for the default model. "
                f"{RECOMMENDED_FREE_GIB:g} GiB free is recommended for setup."
            )

        with ui.column():
            ui.heading("Hardware")
            with ui.column():
                self._draw_hardware(ui, hardware)
            ui.text_wrapped(f"NVIDIA CUDA with native BF16. Plugin minimum: {MINIMUM_VRAM_GIB:g} GiB VRAM. Recommended: 16 GiB.")

        with ui.column():
            ui.spacing()
            self._draw_setup_buttons(ui, missing, hardware)

    def _draw_storage(self, ui: Any) -> None:
        self._check_storage()
        space = self._storage
        if space is None:
            return
        ui.label(f"Plugin drive: {space['package_free_gib']:.1f} GiB free")
        ui.label(f"Model cache: {space['cache_free_gib']:.1f} GiB free")
        ui.label(f"Dataset drive: {space['output_free_gib']:.1f} GiB free")
        if not space["package_sufficient"] or not space["cache_sufficient"] or not space["output_sufficient"]:
            ui.text_colored("Available disk space is low.", (1.0, 0.65, 0.2, 1.0))

    def _draw_hardware(self, ui: Any, hardware: dict[str, object] | None) -> None:
        if hardware is None:
            self._refresh_hardware()
            ui.label("Checking NVIDIA hardware...")
            return

        total = hardware.get("total_vram_gib")
        free = hardware.get("free_vram_gib")
        with ui.column():
            if hardware.get("detected"):
                ui.label(str(hardware["name"]))
            if isinstance(total, (int, float)) and isinstance(free, (int, float)):
                ui.label(f"VRAM: {free:.1f} GiB free of {total:.1f} GiB")
        with ui.column():
            if hardware.get("supported") is False:
                ui.text_colored(str(hardware["message"]), (1.0, 0.35, 0.25, 1.0))
            elif hardware.get("supported") is None:
                ui.text_wrapped(str(hardware["message"]))
            elif isinstance(free, (int, float)) and free < LOW_FREE_VRAM_GIB:
                ui.text_colored("Available VRAM is low.", (1.0, 0.65, 0.2, 1.0))

    def _draw_setup_buttons(self, ui: Any, missing: tuple[str, ...], hardware: dict[str, object] | None) -> None:
        with ui.row() as row:
            row.enabled = not self._busy()
            if self._button(row, "Refresh Hardware", full_width=True):
                self._refresh_hardware()
        if hasattr(lf.ui, "form_dialog") or hasattr(lf.ui, "open_url"):
            with ui.row() as row:
                row.enabled = not self._busy()
                if self._button(row, "LingBot License", full_width=True):
                    self._show_lingbot_license()
        with ui.row() as row:
            row.enabled = (
                not self._busy()
                and (self._storage is None or bool(self._storage["package_sufficient"]))
                and (hardware is None or hardware.get("supported") is not False)
            )
            if self._button(row, "Install Dependencies" if missing else "Repair Dependencies", full_width=True):
                self._start_install()

    def _show_lingbot_license(self) -> None:
        show_dialog = getattr(lf.ui, "form_dialog", None)
        open_url = getattr(lf.ui, "open_url", None)
        if not show_dialog:
            if open_url:
                open_url(CC_LICENSE_URL)
            return

        root = Path(__file__).resolve().parents[1]
        try:
            legal_code = (root / "LICENSES" / "CC-BY-NC-4.0.txt").read_text(encoding="utf-8")
            notices = (root / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        except OSError as exc:
            lf.log.warn(f"LingBot-Map could not read the bundled license text: {exc}")
            if open_url:
                open_url(LINGBOT_NOTICES_URL)
            return

        # The browser button opens the precise upstream notices and their links.
        # Use plain labels for Markdown links inside the native dialog.
        notices = re.sub(r"\[([^\]]+)\]\([^\n)]+\)", r"\1", notices)
        notices = re.sub(r"^#+ ", "", notices, flags=re.MULTILINE)

        def paragraphs(document: str) -> str:
            return "".join(
                f'<p style="margin-bottom: 9dp;">{escape(" ".join(part.split()))}</p>'
                for part in re.split(r"\n\s*\n", document.strip()) if part.strip()
            )

        body = (
            '<div style="height: 320dp; overflow-y: auto; padding-right: 12dp;">'
            + paragraphs(notices)
            + '<p style="font-weight: bold; margin-bottom: 9dp;">Full CC BY-NC 4.0 legal text</p>'
            + paragraphs(legal_code)
            + "</div>"
        )
        actions = {"Upstream Notices": LINGBOT_NOTICES_URL, "Official CC License": CC_LICENSE_URL}

        def on_close(label: str, _values: Any) -> None:
            if open_url and label in actions:
                open_url(actions[label])

        buttons = [{"label": label, "style": "secondary"} for label in actions] if open_url else []
        buttons.append({"label": "Close", "style": "primary"})
        show_dialog("lingbot-license", "LingBot-Map 2 License and Notices", body, buttons, on_close)

    def draw(self, ui: Any) -> None:
        # Workers publish results. Only the UI thread interacts with the scene.
        with self._lock:
            error = self._pending_error
            self._pending_error = None
            finished = self._finished_dataset
            self._finished_dataset = None
        if error:
            lf.log.error(error)
        if finished:
            dataset, use_depth, use_normals = finished
            self._open_dataset(dataset, use_depth=use_depth, use_normals=use_normals)
            if self.tab == "Open Dataset":
                self._refresh_datasets()
        if self._viewport_subscription is None:
            self._apply_import_viewport()

        with ui.column():
            self._draw_section_picker(ui)
        ui.separator()
        with ui.column():
            # Tab bodies have different widgets. Give each its own widget IDs
            # so changing tabs replaces the whole body in its new draw order.
            ui.push_id(self.tab)
            try:
                if self.tab == "Reconstruct":
                    self._draw_reconstruct(ui)
                elif self.tab == "Open Dataset":
                    self._draw_datasets(ui)
                else:
                    self._draw_setup(ui)
            finally:
                ui.pop_id()
        with ui.column():
            self._draw_status(ui)

    def _draw_status(self, ui: Any) -> None:
        busy = self._busy()
        with self._lock:
            status, progress, failed, job = self._status, self._progress, self._failed, self._job
            elapsed, started_at = self._job_elapsed, self._job_started_at
        if busy or status:
            ui.separator()
        if busy:
            ui.progress_bar(progress, f"{progress:.0%}")
        if job == "Reconstruction":
            seconds = int(monotonic() - started_at if elapsed is None else elapsed)
            minutes, seconds = divmod(seconds, 60)
            hours, minutes = divmod(minutes, 60)
            duration = f"{hours}h {minutes:02d}m {seconds:02d}s" if hours else f"{minutes}m {seconds:02d}s"
            label = "Reconstruction time" if progress >= 1.0 else "Elapsed"
            ui.label(f"{label} {duration}")
        if status:
            if failed:
                ui.text_colored(status, (1.0, 0.4, 0.3, 1.0))
            else:
                ui.text_wrapped(status)
        if busy:
            with ui.row() as row:
                row.enabled = not self._cancel.is_set()
                if self._button(row, f"Cancel {job}"):
                    self._cancel.set()
                    self._status_changed("Cancelling after the current operation...")
