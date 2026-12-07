# Third-Party Notices

## LingBot-Map 2.0

Copyright 2026 The Robbyant Team Authors. Robbyant licenses its original
[LingBot-Map 2.0 code](https://github.com/Robbyant/lingbot-map-v2) and
[Base Streaming model weights](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)
under [Creative Commons Attribution-NonCommercial 4.0 International](LICENSES/CC-BY-NC-4.0.txt).

The encoder and other adapted components retain their original terms.

- [DINOv3 License](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSES/DINOv3-License.txt)
  for components adapted from Meta's DINOv3.
- [FAIR Noncommercial Research License v1](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSES/FAIR-Noncommercial-Research-License-v1.txt)
  for applicable encoder components adapted from VGGT-Omega.
- [Apache License 2.0](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSES/Apache-2.0.txt)
  for applicable layers and visualization components.

See [Robbyant's complete third-party notices](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSES/THIRD_PARTY.md)
for file-by-file attribution and further upstream projects.

## How the plugin obtains LingBot

Install Dependencies downloads a pinned archive directly from
[Robbyant's official GitHub repository](https://github.com/Robbyant/lingbot-map-v2/archive/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf.zip).
The first online reconstruction fetches the default weights directly from the
official Hugging Face model repository. For local checkpoints, users can
download the files separately from
[Hugging Face](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)
or [ModelScope](https://modelscope.cn/models/Robbyant/lingbot-map-v2).
The Git repository and its source archives contain only the wrapper,
documentation, and license texts.

Noncommercial terms apply to use covered by the upstream licenses. Obtain
separate permission from the applicable rightsholders before commercial use.
Each user is responsible for complying with the applicable third-party terms.

## Host and external tools

- [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) is the required
  host application and is distributed under
  [GPL-3.0](https://github.com/MrNeRF/LichtFeld-Studio/blob/master/LICENSE).
- [FFmpeg](https://ffmpeg.org/legal.html) is an optional external video decoder.
  Its license depends on the build.
- [VapourSynth](https://github.com/vapoursynth/vapoursynth) is an optional
  external video preprocessing tool licensed under
  [LGPL-2.1](https://github.com/vapoursynth/vapoursynth/blob/master/COPYING.LESSER).
  The plugin neither installs nor invokes it.
- The installer downloads PyTorch, FlashInfer, OpenCV, NumPy, SciPy, Pillow,
  einops, Hugging Face Hub, and Safetensors into the local Python environment.
  The packages and their dependencies retain their own license notices.

The wrapper's [GPL-3.0 license](LICENSE) applies to the original wrapper code.
The wrapper is provided as is, without warranty.
