# Setup and usage

## Setup

1. To install from GitHub, paste the repository URL into LichtFeld Studio's
   Plugin Marketplace. For a manual install, extract the repository ZIP and
   copy the folder containing `pyproject.toml` to `%USERPROFILE%\.lichtfeld\plugins\`.
2. Open **LingBot-Map-2** in the plugin manager and load it, then open the
   **LingBot-Map 2** panel.
3. In **Setup**, check hardware and storage, then click **Install Dependencies**.
   Restart LichtFeld Studio after the installation finishes.

Reconstruction requires an NVIDIA GPU with native BF16 support. The installer
uses PyTorch 2.8 with CUDA 12.8. The plugin checks for an 8 GiB GPU and recommends
16 GiB. Free VRAM requirements depend on the model and number of retained
keyframes. Allow about 12 GiB for Python dependencies and another 4.5 GiB for the
default model. FlashInfer may need the CUDA toolkit and Visual Studio C++ build
tools on Windows when it compiles kernels for the first run.

If dependency installation fails, see the LichtFeld application log for the
error and use **Repair Dependencies** after addressing it. FFmpeg on PATH speeds
up video extraction when available. LingBot uses OpenCV for model preprocessing.

## Reconstruct

1. Choose **Video** or **Image folder** and select a source.
2. Choose the output folder. Each source gets a subfolder named after it.
3. Click **Extract, Reconstruct & Load**. When the dataset opens, start training
   in LichtFeld using the normal training controls.

Reconstruction needs at least eight usable frames. Start with a short
walkthrough at 3 frames per second. The first online run downloads model weights
if they are missing and may pause while FlashInfer builds its CUDA kernels.
The plugin releases inference VRAM before opening the dataset.

Auto-level estimates vertical from the camera orientations. Depth export saves
filtered float TIFF sidecars in depths/ and enables **Use Depth Loss** on
supported LichtFeld builds. Both options are on by default. **Advanced settings**
includes blur filtering, keyframe spacing, point budget, depth confidence,
and local or cached model weights.

The output contains images/, sparse/0/ with camera and point files, and depths/
when enabled. Depth is in LingBot's reconstruction units. A positive **Depth Loss
Weight** is required for training to use it.

## Open Dataset

Select an entry under **Saved reconstructions** or browse to the dataset folder.
Click **Open Dataset** to import it directly without rerunning reconstruction.
**Use saved depth maps** defaults to on. To generate depth for an older scan
whose export has no depth folder, use **Reconstruct** and enable **Create a
separate dataset** in Advanced settings. This preserves the earlier output.

**Setup → LingBot License** opens the full CC BY-NC 4.0 text and the attribution
notice. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for download sources
and the other upstream license terms.
