# Credits

This recipe stands on other people's work. Thank you to:

- **Z.ai** for [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4-BF16) and its MTP layer, under the GLM-5.4 License.
- **Ash Hart** ([ashhart](https://github.com/ashhart)) for [TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0. The
  engine, its GLM family, the server and the kernels are TensorFold's. `patches-zig/` adds GLM-5.4 and stays under Apache-2.0.
- **Bizuayeu** ([Bizuayeu](https://github.com/Bizuayeu)) for patches 0023 to 0027, which fix how the model's second set of
  keys is stored and let several conversations share a pass, and for the reference answers behind the quality table.
- **FITQ** ([Morrowmake/fitq](https://github.com/Morrowmake/fitq)) for the format and the converter that made the pack.
- **Inferact** for the [DFlash2 drafter](https://huggingface.co/Inferact/GLM-5.4-DFlash2), under the GLM-5.4 License.
- **Mia's AI Lab** ([MiaAI-Lab](https://github.com/MiaAI-Lab)) for the TensorFold image used as the CUDA base.
- **xgrammar** ([mlc-ai/xgrammar](https://github.com/mlc-ai/xgrammar), Apache-2.0) for structured output and tool calls.
- **Zig** ([ziglang.org](https://ziglang.org), MIT), the compiler TensorFold is built with.
- **libjpeg-turbo** ([libjpeg-turbo.org](https://libjpeg-turbo.org)) and **libwebp**
  ([chromium.googlesource.com/webm/libwebp](https://chromium.googlesource.com/webm/libwebp)), built into the base image.
- **FFmpeg** ([ffmpeg.org](https://ffmpeg.org), LGPL 2.1), which decodes video. The image builds it with decoders only.

Any errors in this recipe are mine, not theirs.
