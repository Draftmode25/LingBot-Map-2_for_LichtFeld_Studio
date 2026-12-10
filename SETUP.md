# Installation and User Guide

## Install from LichtFeld Studio

Use LichtFeld Studio 0.4.2 or newer with plugin API 1.

1. Click the puzzle-piece icon at the bottom of the left toolbar to open the
   **Plugin Marketplace**.

   ![LichtFeld Studio viewport with an arrow pointing at the Plugin Marketplace icon](docs/assets/open-plugin-marketplace.png)

2. Expand **GitHub URL or shorthand**, paste the repository URL below, and
   click **Install**.

   ```text
   https://github.com/Draftmode25/LingBot-Map-2_for_LichtFeld_Studio
   ```

   ![Plugin Marketplace with the repository URL entered and an arrow pointing at the Install button](docs/assets/install-from-github.png)

3. Find **LingBot-Map-2** in the plugin manager and click **Load** if it is
   inactive. Open the **LingBot-Map 2** viewport tab.
4. Open **Reconstruct**, select a video or image folder and an output folder, then click
   **Extract, Reconstruct & Load**. The plugin installs missing dependencies
   and continues reconstruction when setup succeeds.

Open **Setup** to review hardware, storage, and the **LingBot License** or
to install or repair dependencies separately.

For a manual Windows installation, extract the GitHub source ZIP and copy the
folder containing `pyproject.toml` and `__init__.py` under
`%USERPROFILE%\.lichtfeld\plugins\`. Restart LichtFeld Studio to discover the
plugin, then follow steps 3 and 4.

## Hardware and storage

Reconstruction requires an NVIDIA GPU with native BF16 support. The installer
uses PyTorch 2.8 with CUDA 12.8. The plugin checks for an 8 GiB GPU and recommends
16 GiB. Free VRAM requirements depend on the model and number of retained
keyframes. Allow about 12 GiB for Python dependencies and another 4.5 GiB for the
default model. Keep about 20 GiB free for setup, plus room for datasets.

## Reconstruct

1. Choose **Video** or **Image folder** and select a source.
2. Choose the output folder. Each source gets a subfolder named after it. The
   plugin reopens a completed dataset in that subfolder by default. Enable
   **Create a separate dataset** under **Advanced settings** to run again with
   different settings while keeping the earlier result.
3. Click **Extract, Reconstruct & Load**. When the dataset opens, start training
   in LichtFeld using the normal training controls.

Reconstruction needs at least eight usable frames. Start with a short
walkthrough at 3 frames per second. The first online run downloads model weights
if they are missing and may pause while FlashInfer builds its CUDA kernels.
The plugin releases inference VRAM before opening the dataset.
The elapsed timer starts with frame preparation and stops after dataset export.
It includes any first-run model download or kernel compilation and stays visible
after the job finishes. Training time is tracked separately by LichtFeld.

**Automatic frame count** uses the selected video FPS or all images in a folder,
up to 1,200 frames. At 3 FPS, a 30-second clip gives about 90 frames and a
five-minute clip gives about 900. Turn off automatic frame count to edit
**Maximum frames**. If a limit applies, the plugin spreads the samples across
the full source. Blur filtering can reduce the final count.

In **Advanced settings**, **Keyframe interval** defaults to 0 for automatic
selection of up to 320 persistent GPU keyframes, within the model's capacity.
Every sampled frame still produces a prediction. A positive interval overrides
the automatic selection.

Auto-level estimates vertical from the camera orientations. Depth export saves
filtered float TIFF sidecars in depths/ and enables **Use Depth Loss** on
supported LichtFeld builds. Both options are on by default. **Advanced settings**
includes blur filtering, keyframe spacing, point budget, depth confidence,
and local or cached model weights.

The output contains images/, sparse/0/ with camera and point files, and depths/
when enabled. Depth is in LingBot's reconstruction units. A positive **Depth Loss
Weight** is required for training to use it.

The default streaming checkpoint uses a 512 × 288 landscape input. LingBot
center-crops portrait footage for inference. The dataset saves the original
frames and maps the estimated camera intrinsics back to those frames.

The streaming model predicts depth in its own scene units and exposes no
reconstruction-distance setting. The plugin samples points evenly from the
valid pixels that pass **Depth confidence threshold** and uses the same
threshold for the training depth maps. A lower threshold can retain more
predicted geometry and may add noise.

**Geometry preset** changes how the initial point budget is distributed within
each frame. **Balanced** samples evenly. **Nearby surfaces** and **Distant
surfaces** favor the nearer or farther half of the accepted depths. All presets
use the same confidence threshold, camera calibration, and training depth maps.
Enable **Create a separate dataset** to compare presets on the same clip.

**Use normals** is on by default. On supported LichtFeld builds it
enables **Normal Loss** and **Auto-generate Normals**. LichtFeld uses existing
normal maps and generates missing ones at training start. This can add
preparation time and affects training rather than LingBot's initial point cloud.

## Open Dataset

Select an entry under **Saved reconstructions** or browse to the dataset folder.
Click **Open Dataset** to import it directly without rerunning reconstruction.
Plugin imports use **Point Size** 0.001 and **Camera Frustums** scale 0.01.
You can adjust either value in LichtFeld's **Rendering** panel after import.
**Use saved depth maps** defaults to on. To generate depth for an older scan
whose export has no depth folder, use **Reconstruct** and enable **Create a
separate dataset** in Advanced settings. This preserves the earlier output.

**Setup → LingBot License** opens the full CC BY-NC 4.0 text and the attribution
notice. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for download sources
and the other upstream license terms.

## Troubleshooting

- **Setup fails.** Read the error in the LichtFeld application log. Fix the
  reported problem and select **Repair Dependencies** if available.
- **The first reconstruction pauses before processing frames.** Check the
  status for the model download or FlashInfer compilation. On Windows,
  compilation may require the CUDA Toolkit and Visual Studio C++ Build Tools
  with the Windows SDK.
- **Video extraction fails.** The plugin prefers FFmpeg on PATH and can fall
  back to OpenCV. OpenCV is also used by LingBot for model preprocessing.
- **Reconstruction runs out of GPU memory.** Stop training and close other GPU
  workloads. Try fewer frames or increase **Keyframe interval** to retain fewer
  frames in the model cache.
- **Depth loss is unavailable.** Check that the dataset contains a `depths/`
  folder and that your LichtFeld build exposes **Use Depth Loss** in training.
