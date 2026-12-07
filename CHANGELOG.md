# Changelog

## 0.2.1

- Added a live elapsed timer and a final duration for reconstruction.
- Fixed OpenCV loading in Windows vcpkg builds and made setup display the
  dependency check failure ahead of compiler warnings.

## 0.2.0

First public version of the plugin.

- Reconstructs video and image sequences into a COLMAP dataset and opens the
  cameras and initial point cloud in LichtFeld Studio.
- Exports optional depth maps for supported LichtFeld training builds and
  offers auto-leveling from the camera orientations.
- Reopens saved datasets and provides in-app hardware and storage checks,
  dependency installation, and third-party license notices.
