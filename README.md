# LingBot-Map 2 for LichtFeld Studio

Reconstruct a video or image sequence into a COLMAP dataset. Open the cameras,
initial point cloud, and optional depth maps in LichtFeld Studio for Gaussian
splat training.

## Why use LingBot-Map 2?

- **Faster path from footage to training.** LingBot-Map estimates camera poses,
  intrinsics, and depth as frames arrive, skipping the separate feature matching
  and bundle adjustment steps used by conventional structure from motion (SfM).
  This can shorten reconstruction time, depending on the input, hardware,
  and settings. [LingBot-Map streaming workflow](https://github.com/Robbyant/lingbot-map-v2)
- **Useful for indoor walkthroughs.** Plain walls and other low-texture surfaces
  can make traditional feature matching unreliable. LingBot-Map predicts dense
  depth from the image sequence, which gives the plugin more geometry to draw
  from when building the initial point cloud. [COLMAP capture guidance](https://colmap.readthedocs.io/en/stable/tutorial.html#structure-from-motion) · [Robbyant's apartment reconstruction](https://github.com/Robbyant/lingbot-map-v2#example-reconstructions)
- **Train in LichtFeld Studio.** The plugin opens the reconstructed cameras and
  point cloud as a standard COLMAP dataset. Optional depth maps can provide
  additional supervision in LichtFeld builds that support depth loss.

## Quick install

Use LichtFeld Studio 0.4.2 or newer with plugin API 1. Reconstruction requires
an NVIDIA CUDA GPU with native BF16 support. The plugin checks for at least
8 GiB VRAM and recommends 16 GiB. Allow about 20 GiB of free disk space for setup.

1. Click the puzzle-piece icon in LichtFeld Studio's left toolbar to open the
   **Plugin Marketplace**.
2. Expand **GitHub URL or shorthand**, paste the URL below, then click **Install**.

   ```text
   https://github.com/Draftmode25/LingBot-Map-2_for_LichtFeld_Studio
   ```

3. Load **LingBot-Map-2** if it is inactive, then open its **LingBot-Map 2** tab.
4. In **Reconstruct**, choose a video or image folder and an output folder. Click
   **Extract, Reconstruct & Load**. The plugin installs missing dependencies
   and downloads the default model weights on the first run. Once the dataset
   opens, start training in LichtFeld.

Use **Setup** for hardware and storage checks, the upstream license, and
manual dependency installation or repair.

## Documentation

- [Installation and User Guide](SETUP.md) walks through the LichtFeld Plugin
  Marketplace with screenshots and explains how to reconstruct and reopen a dataset.
- [Development Guide](docs/DEVELOPMENT.md) explains the reconstruction pipeline,
  repository layout, and how to test a local checkout.
- [Changelog](CHANGELOG.md) lists the changes in each release.

## Project status and maintenance

I built this independent community plugin and am sharing it for others to try.
I work on it in my spare time and have no regular maintenance or update
schedule. I may revisit it if there is enough interest and I have time.
Compatibility updates and support are best effort.

## Development disclosure

I developed this plugin with substantial assistance from OpenAI Codex. The
plugin is provided as is, without warranty, to the extent permitted by
applicable law. Use it at your own risk and keep backups of important work.
See the [GPL-3.0 license](LICENSE) for the warranty and liability terms.

## License & Third-Party Attribution

The original plugin wrapper is licensed under [GPL-3.0-only](LICENSE).

The Robbyant Team licenses its original LingBot-Map 2.0 code and Base Streaming
weights under [CC BY-NC 4.0](LICENSES/CC-BY-NC-4.0.txt). Components incorporated
upstream retain their respective terms, including the DINOv3 License, Meta's
FAIR Noncommercial Research License v1, and Apache-2.0 where applicable.

The upstream noncommercial licenses do not grant commercial-use rights. Users
are responsible for complying with the applicable third-party terms and
obtaining separate permission from the relevant rightsholders before commercial
use. The plugin downloads the upstream package and default weights separately.
Those files are not included in this repository or its source archives.

Thanks to [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) (GPL-3.0)
and [VapourSynth](https://github.com/vapoursynth/vapoursynth) (LGPL-2.1).
LichtFeld is the required host. VapourSynth is an optional external tool for
preparing input video.

In LichtFeld, open **Setup**, then **LingBot License**, to read the upstream
license and notices. See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for source
and license links.
