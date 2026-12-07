# LingBot-Map 2 for LichtFeld Studio

Reconstruct a video or image sequence into a COLMAP dataset. Open the cameras,
initial point cloud, and optional depth maps in LichtFeld Studio for Gaussian
splat training.

- **Setup** checks hardware and installs reconstruction dependencies.
- **Reconstruct** extracts frames, builds a dataset, and opens it in the scene.
- **Open Dataset** opens a saved reconstruction directly from disk.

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

See [Third-Party Notices](THIRD_PARTY_NOTICES.md) for source and license links.
