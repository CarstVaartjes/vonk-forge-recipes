# Credits

InkSpark-Mini stands on other people's work. Thank you to:

- **Thinking Machines** for [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0),
  the model InkSpark-Mini serves, with its vision tower and its bundled DSpark drafter (`DRAFTER=dspark`).
- **Inco AI** for [Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (Apache-2.0), the
  drafter InkSpark-Mini uses by default. `scripts/fetch_dflash2.sh` reads it unmodified at a pinned revision.
- **z-lab** ([DFlash](https://github.com/z-lab/dflash), MIT) by Jian Chen, Yesheng Liang and Zhijian Liu: the block
  diffusion method the drafter follows.
- **TensorFold** ([ashhart/TensorFold](https://github.com/ashhart/TensorFold), Apache-2.0) by Ash Hart. The engine,
  its server, kernels and build are TensorFold's. InkSpark-Mini is a set of patches on top of release v1.3.3
  (`patches-zig/`), and those patches stay under Apache-2.0.
- **turboderp** for [exllamav3](https://github.com/turboderp-org/exllamav3) (MIT): the EXL3 format and quantiser used
  to build the pack, and the reference forward the engine is checked against.
- **Hugging Face transformers** ([huggingface/transformers](https://github.com/huggingface/transformers), Apache-2.0):
  its `inkling2_loop` model code is the architecture reference for the loop.
- **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm), Apache-2.0) and **SGLang**
  ([sgl-project/sglang](https://github.com/sgl-project/sglang), Apache-2.0): their Inkling 2 Mini code is the second
  reference for the loop and the drafter's taps.
- **Mia's AI Lab** ([MiaAI-Lab](https://github.com/MiaAI-Lab)) for the GLM-5.3 TensorFold image used as the CUDA base of
  `docker/Dockerfile.build`, and for the one-Spark Inkling 2 Mini recipe whose patches 0018, 0021, 0027, 0031, 0032,
  0033 and 0041 our DFlash2 patches (`0043`-`0045`) follow: the drafter's port, its hot vocabulary, the held blocks and
  block verification.
- **tonyd2wild** ([tonyd2wild](https://github.com/tonyd2wild)): the NVFP4 DFlash2 port for Inkling 2 Mini
  ([Inkling-2-Mini-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark), Apache-2.0) that
  patch `0043` follows.
- **knapcio** ([knapcio](https://github.com/knapcio)): the 64K hot-vocabulary list in patch `0043` (after FR-Spec, Zhao
  et al., 2025), from their SGLang recipe
  [Inkling-2-Mini-1x-DGX-Spark](https://github.com/knapcio/Inkling-2-Mini-1x-DGX-Spark) (MIT).
- **Block verification** (Sun et al., ICLR 2025): the sampled verification in patch `0045`.
- **Zig** ([ziglang.org](https://ziglang.org), MIT): the compiler TensorFold's engine is built with.
- **libjpeg-turbo** ([libjpeg-turbo.org](https://libjpeg-turbo.org), IJG/BSD-style) and **libwebp**
  ([chromium.googlesource.com/webm/libwebp](https://chromium.googlesource.com/webm/libwebp), BSD-3-Clause): built into
  the image so the server decodes JPEG and WebP pictures.
- Evaluation data in `tools/g7/data`: **GSM8K** (Cobbe et al., MIT), **MMLU-Pro** (TIGER-Lab, MIT) and
  **Global-MMLU-Lite** (Cohere Labs, Apache-2.0).

Any errors in InkSpark-Mini are mine, not theirs.
