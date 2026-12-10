# Changelog

## 0.2.8

- Install missing dependencies from **Extract, Reconstruct & Load** and
  continue reconstruction when setup succeeds.
- Align file and folder pickers with the other controls at every panel width.

## 0.2.7

- Restore optional geometry presets with the same confidence threshold in
  every preset. Balanced remains the default.
- Let field labels grow and wrap with the panel, and rename the normals
  checkbox to **Use normals**.

## 0.2.6

- Restore the original checkpoint-sized model input and COLMAP camera
  calibration. The default model uses a 512 × 288 landscape center crop.

## 0.2.5

- Remove the geometry presets and restore even point sampling with a single
  confidence threshold.

## 0.2.4

- Correct camera focal lengths for square-pixel images so COLMAP frustums
  match the footage aspect ratio and the initial points use the same calibration.

## 0.2.3

- Match the streaming model's input to the source aspect ratio, preserving
  much more of portrait and non-widescreen footage.
- Add Balanced, Nearby surfaces, and Distant surfaces presets for the
  initial point cloud.
- Enable LichtFeld Studio's normal supervision and automatic generation
  of missing normal maps by default when importing a dataset.

## 0.2.2

- Dataset imports apply the smallest point size and camera frustum scale after
  LichtFeld finishes loading, including when the Training tab is active.
- Automatic frame count samples the full source at the chosen video FPS, up to
  1,200 frames. Manual caps also spread frames across the full source.
- Automatic keyframes limit the persistent GPU cache while keeping predictions
  for every sampled frame.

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
