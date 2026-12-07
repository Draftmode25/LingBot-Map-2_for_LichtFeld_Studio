# LingBot-Map 2 for LichtFeld Studio

Reconstruct a video or image sequence into a COLMAP dataset. Open the cameras,
initial point cloud, and optional depth maps in LichtFeld Studio for Gaussian
splat training.

Install from the repository URL in LichtFeld Studio's Plugin Marketplace,
or extract the source ZIP into a folder under `%USERPROFILE%\.lichtfeld\plugins\`.
The plugin folder must contain `pyproject.toml` and `__init__.py` at its top level.
Look for **LingBot-Map-2** in the plugin manager and **LingBot-Map 2** in the viewport tabs.

- **Setup** checks hardware and installs reconstruction dependencies.
- **Reconstruct** extracts frames, builds a dataset, and opens it in the scene.
- **Open Dataset** opens a saved reconstruction directly from disk.

See the [setup and usage guide](SETUP.md).

## License & Third-Party Attribution

The original plugin wrapper is licensed under [GPL-3.0-only](LICENSE) and is
provided as is, without warranty, as described in the license.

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

See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for source and license links.
