# Development Guide

## How reconstruction works

1. The panel starts a background job that extracts video frames or prepares
   images from a folder. The optional sharpness filter removes blurry frames.
2. The LingBot-Map streaming model estimates a camera pose, intrinsics, depth,
   and confidence for each processed image. The runner releases its model,
   cached tensors, and CUDA memory before passing the results to the exporter.
3. The exporter maps intrinsics back to the saved frame dimensions and converts
   poses to COLMAP's world-to-camera convention. It uses high-confidence depth
   pixels to create the initial colored point cloud and saves optional depth
   maps. With auto-level enabled, it rotates the cameras and points together
   using the camera orientations.
4. The panel opens the finished dataset in LichtFeld Studio and enables depth
   supervision when supported and requested. The user starts training in
   LichtFeld.

## Repository layout

| Path | Role |
| --- | --- |
| [`pyproject.toml`](../pyproject.toml) and [`__init__.py`](../__init__.py) | Plugin metadata and lifecycle |
| [`panels/main_panel.py`](../panels/main_panel.py) | Panel, background job controls, and dataset loading |
| [`installer.py`](../installer.py) | Dependency setup, hardware checks, and storage estimates |
| [`native_runtime.py`](../native_runtime.py) | Loads the Python ABI DLL for Windows vcpkg builds |
| [`pipeline.py`](../pipeline.py) | Reconstruction stages and dataset output handling |
| [`extraction.py`](../extraction.py) | Video decoding, image preparation, and sharpness filtering |
| [`reconstruction.py`](../reconstruction.py) | LingBot-Map streaming inference and GPU cleanup |
| [`colmap.py`](../colmap.py) | COLMAP export, point sampling, orientation, and depth maps |

## Test a local checkout

Clone the repository and follow the manual installation instructions in the
[Installation and User Guide](../SETUP.md). For a Python syntax check on
Windows, run this from the checkout root.

```powershell
py -m compileall -q __init__.py colmap.py extraction.py installer.py native_runtime.py pipeline.py reconstruction.py panels
```

In LichtFeld Studio, run **Extract, Reconstruct & Load** on a short indoor
walkthrough in an empty output folder. Check that `images/` and `sparse/0/`
contain the sampled images and COLMAP files, that the cameras and point cloud
appear in the viewport, and that the depth maps are picked up on a build with
depth training support. Use **Open Dataset** to reopen the result without
rerunning inference.

For a bug report, include your LichtFeld version, operating system, GPU,
whether the failure occurred in setup or reconstruction, and the relevant
application log excerpt. Remove private paths and credentials before sharing.
Keep test datasets, model caches, downloaded upstream code, and weights out of
commits. See [Third-Party Notices](../THIRD_PARTY_NOTICES.md).
