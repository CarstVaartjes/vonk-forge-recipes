# Credits

LingSpark 3.2 stands on other people's work. Thank you to:

- **inclusionAI** for [Ling-3.2-flash](https://huggingface.co/inclusionAI/Ling-3.2-flash) (MIT): the model this
  recipe serves, its FP8 release that our pack was quantised from, its MTP layer and its own processor code, which
  our picture and video path was checked against.
- **TensorFold** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0) by Ash Hart
  ([@ashxhart](https://x.com/ashxhart)) and its contributors. The engine, the TFQ pack format, its Zig/CUDA build,
  the shared Qwen vision tower, CUDA graphs, the prompt cache and two-rank serving are TensorFold's; LingSpark 3.2 is
  a set of patches on TensorFold main (`patches-zig/`).
- **Tech2Wild** ([tonyd2wild](https://github.com/tonyd2wild)) for
  [Ling-3.2-flash-NVFP4-4x-DGX-Spark](https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark), a vLLM recipe
  for the same model on four Sparks. Several of our serving changes started as ideas from it: checking Ling's
  tool-call format and reasoning field, drafting for every stream, interleaving prompt reads with decode, trying a
  third draft, and checking vision with a plain red picture first.
- **FFmpeg** (LGPL 2.1 or later) for video decoding in the image; see `NOTICE`.
