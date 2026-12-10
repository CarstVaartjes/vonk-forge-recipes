# Credits

[Nosia-ai](https://github.com/nosia-ai) maintains this fork of the [single-Spark recipe by MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold).
The recipe scripts and documentation are [MIT-licensed](LICENSE). The image built by `scripts/prepare.sh` also carries TensorFold’s license files.

## Model

- **[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** by the Qwen team (Alibaba):
  the official block-FP8 weights, MTP head, vision tower and compatible tokenizer served by this recipe
  ([Apache-2.0](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/LICENSE)).
- **[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)**: the external drafter used by Nosia v4. Its configuration and weights are supplied separately.

## Inference engine

- **[TensorFold](https://github.com/ashhart/TensorFold)** and its Zig engine (`tensorfold-native`, branch
  [`zig-flashnext`](https://github.com/ashhart/TensorFold/tree/zig-flashnext)) by Ash Hart
  ([ashhart](https://github.com/ashhart)) and the TensorFold contributors (Apache 2.0 from v0.6.0; code written before
  v0.6.0 keeps its MIT notice): the engine that serves the model, its CUDA runtime and kernels, MTP drafting with
  exact verification and the OpenAI-compatible server. `scripts/prepare.sh` builds it from TensorFold's source at the
  commit pinned in `scripts/config.sh`.
  The Flash Next CUDA engine in this recipe is ported from TensorFold's Python Flash Next CUDA engine, written by
  Ash Hart and the TensorFold contributors ([contributors](https://github.com/ashhart/TensorFold/graphs/contributors));
  their authorship is recorded in TensorFold's history.
- **[John Rowley (`robbert229`) and the Qwen4 port contributors](https://github.com/robbert229/Qwen4-35B-A3B-Single-DGX-Spark-TensorFold/tree/76bb567c8d7904be8ec5d5f2b7d0bad676ad0a9e)**:
  [`patches/qwen4/`](patches/qwen4) carries patches `0014`–`0017` unchanged from that revision. They backport TensorFold’s `qwen4_moe` alias
  (Ash Hart and contributors, `54c7d03a`), specialize the GB10 kernels and host code for Qwen4, load block-FP8 experts with FP32 scales,
  and optionally requantize BF16 projections to MXFP8. The [operator guide](docs/qwen4-fp8.md) distinguishes the port authors' measurements from the local GB10 measurements.
- The optional [Qwen4 NVFP4 patch](patches/qwen4-nvfp4/0018-qwen4-nvfp4-runtime.patch) is local to this recipe. It fits group scales at load and uses TensorFold's existing NVFP4 packers and inference kernels.
- The [MTP proposal list](patches/qwen4-nvfp4/0019-qwen4-ranked-draft-vocabulary.patch) uses token frequencies from [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) (OpenAssistant contributors, Apache-2.0) and the Python 3.12 standard library (Python Software Foundation and contributors). The recipe includes only token IDs. The [small-row attention output kernel](patches/qwen4-nvfp4/0020-qwen4-small-nvfp4-attention-output.patch) reuses TensorFold's MMA fragment and conversion routines.
- [Patch 0021](patches/qwen4-dflash2/0021-qwen4-dflash2.patch) backports the DFlash2 adapter by **[drowzeys](https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/tree/ee5c8696a4615ddda52bf6eb9182343284aed9f6)** (Apache-2.0), over the TensorFold contributors' Qwen CUDA drafter. The backport adapts the five target taps, per-lane buffers, prompt restore and decision scoring to the official-checkpoint port.
- [Patch 0022](patches/qwen4-c8/0022-flashnext-prompt-logprobs.patch) connects the Qwen4 prompt pass to TensorFold's full-vocabulary CUDA logprob reduction and OpenAI response format. The [SparkModelBench](https://github.com/Enntity/sparkmodelbench) comparisons use Enntity's suite and the pinned RigMark and RigMark Quality workloads by Alex Ellis and OpenFaaS Ltd.
- [Patch 0023](patches/qwen4-dflash2/0023-qwen4-raw-prompt-replay.patch) uses TensorFold's existing prompt-tail snapshot rule for raw Qwen4 completions and scopes in-memory snapshots by the request's `cache_salt`.
- The [Nosia v4 image](docs/qwen4-fp8.md#nosia-v4-image-and-verification) uses the [SGLang Marlin CUDA kernel](https://github.com/sgl-project/sglang/tree/e12f061f3a76f4b2818939fe22f4b10d960b01ed) for its DFlash2 proposal head. The shortlist follows [picom-codenv’s DFlash implementation](https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang/blob/dc9db1e97b090a755868971b3a73b1986a5faaed/patches/dflash_shortlist.py): only the 65,536 token IDs come from the [piconv checkpoint](https://huggingface.co/piconv/Qwen4-35B-A3B-NVFP4-DGX-Spark/tree/2b7de619e63f2c9d82a1977c6c4f9d762a56898a). The head weights come from Qwen’s local BF16 output head.
- **The base patches 0001–0004 and 0006–0013 on TensorFold v1.2.7 are written by MiaAI-Lab** (Mia's AI Lab,
  [MiaAI-Lab](https://github.com/MiaAI-Lab)), under this
  repository's MIT License. They modify TensorFold's own Flash Next CUDA engine, which is by Ash Hart and the TensorFold
  contributors; that code keeps TensorFold's licenses (see `NOTICE`). Patch by patch:
  - `0001-vision-nvidia-fp4-tower`: the CUDA vision tower loads NVIDIA's MXFP8 and NVFP4 vision linears, decoded to bf16 at load. MiaAI-Lab.
  - `0002-vision-image-tokens-16384`: image-token budget 16,384. MiaAI-Lab.
  - `0003-kv-cache-fp8`: adds `--kv-cache fp8`; the FP8 reader keeps the next tile in registers and
    the MTP head's cache stays BF16 while it fits. MiaAI-Lab adapted the format from its GLM patch `0038-glm-kv-fp8` in
    [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold).
  - `0004-prompt-mxfp8-tile`: prompt passes run the wide MXFP8 projections on a 128 x 128 tile (64 x 64 for short calls) with the block scales folded
    into the weights. MiaAI-Lab built the patch on TensorFold's qmmf kernels and fragment helpers by Ash Hart and the TensorFold contributors.
- TensorFold credits MiaAI-Lab’s K32 prompt expert staging patch in its third-party notices.
  The native image and video paths also draw on MiaAI-Lab’s vision patches and the Qwen vision code by Ash Hart and the TensorFold contributors.
- **The Zig CUDA serving path and the CUDA family registry** were authored by Jürgen Schmied
  ([jschmied](https://github.com/jschmied)) in [TensorFold PR #443](https://github.com/ashhart/TensorFold/pull/443)
  (commit [`59e77e8`](https://github.com/ashhart/TensorFold/commit/59e77e8f4b875ce0e863a8c896fc8e424bc539ac)):
  `tensorfold-native` serving CUDA families through one registry, which this recipe's engine runs on.
- TensorFold itself builds on, and credits in its
  [third-party notices](https://github.com/ashhart/TensorFold/blob/zig-flashnext/THIRD_PARTY_NOTICES.md), the
  projects whose code it adapts. Those notices name
  [MLX](https://github.com/ml-explore/mlx) and [mlx-lm](https://github.com/ml-explore/mlx-lm) (Apple, MIT),
  [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (Prince Canuma, MIT),
  [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (turboderp, MIT), and the Qwen Flash Next modeling code in
  Hugging Face [transformers](https://github.com/huggingface/transformers) (the Qwen Team and the Hugging Face team,
  Apache 2.0).
- **[b12x](https://github.com/local-inference-lab/b12x)** by local-inference-lab (Apache-2.0): the one-shot RoCE
  all-gather in the engine implements the RoCEnante protocol of b12x by local-inference-lab; that implementation is
  new code written for this engine. This recipe serves one Spark, so it does not turn that path on.
- **[Zig](https://ziglang.org)** by the Zig Software Foundation and the Zig contributors (MIT): the language and
  compiler TensorFold's Zig engine is written in and built with (0.17.0).

## Recipe

- **[321sssrt-bit](https://github.com/321sssrt-bit)** authored the full-window admission fix and
  `tools/context_boundary.py` in
  [Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold)
  ([issue #1](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/issues/1),
  [PR #2](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/pull/2)): admission counted the draft
  window against `--context`, so a prompt plus `max_tokens` equal to the window was refused. The engine already keeps
  those rows beyond the window. The admission change in the engine patches and `tools/context_boundary.py` are theirs.
- **[sparkDash](https://github.com/MiaAI-Lab/sparkDash)** by MiaAI-Lab supplies the `binary_search` and hash-map workloads used in the [Qwen4 decode measurements](docs/qwen4-fp8.md#reproducing-single-stream-decode).
- **[joernchen](https://github.com/joernchen)** asked for PDF document input in
  [#88](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/88), with a patch that rendered
  pages over PDFium with `libturbojpeg`. TensorFold v1.2.7 took the feature into its own server
  (`zig/src/server/pdf.zig`, `pdf_worker.zig`), so the engine half is upstream's and theirs is the request and the
  design push; `PDF=1`, the pinned `libpdfium.so` in the image and the `--vision-pdf` wiring in `start.sh` are
  MiaAI-Lab's.
- **[MimiTechAi](https://github.com/MimiTechAi)** brought
  [#77](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/issues/77): the scan of the NGC base,
  the list of what can go from it and the `python3-yaml` gotcha that `apt-get autoremove` exposes. `scripts/harden.sh`
  takes those cuts; the opt-in shape, the boot gate and the choice to leave `apt-get upgrade` and every pip version to
  the operator are MiaAI-Lab's.
- **[chai-md](https://github.com/chai-md)** wrote
  [#90](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/pull/90), the video patch for the CUDA
  engine: `patches/0005` is theirs, re-based onto TensorFold v1.2.7 by MiaAI-Lab (the field layout had moved and the patch
  had to be re-split), with `VIDEO=1`, the pinned FFmpeg build and the tests MiaAI-Lab's.
- MiaAI-Lab wrote the original launch scripts (`start.sh`, `stop.sh`, `scripts/`) and checks in `tools/`. `client.py`,
  `needle.py`, `toolcheck.py` and `prompt_reuse.py` are adapted from MiaAI-Lab's two-Spark recipe
  [GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold](https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold);
  `exact.py` is from MiaAI-Lab's Flash Next two-Spark TensorFold recipe.
- The [upstream credits](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/4238157bcddc62d38cdab876be2eea94c8cca8aa/CREDITS.md)
  document the retired patches, including prompt-cache work by [tempeste](https://github.com/tempeste), sliced fills by [BadAd84](https://github.com/BadAd84),
  prefill rows by [MovieMaker93](https://github.com/MovieMaker93), and draft vocabularies by [Javier (jvr0x)](https://github.com/jvr0x).

## Runtime stack

- **[NVIDIA PyTorch container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)**
  (`nvcr.io/nvidia/pytorch:26.07-py3`), the base of the image, with NVIDIA's CUDA (nvcc builds the engine's kernels),
  NCCL and related libraries. Governed by the NVIDIA Software License Agreement and the Product-Specific Terms for
  NVIDIA AI Products.
- **[Triton](https://github.com/triton-lang/triton)** (MIT): the language the engine's Triton kernels are written in;
  the engine replays their compiled cubins.
- **[Hugging Face transformers](https://github.com/huggingface/transformers)** (Apache 2.0): the Qwen vision tower's
  modules and the image processor.
- **[libjpeg-turbo](https://libjpeg-turbo.org/)** (IJG/BSD-3-Clause-like) and **[libwebp](https://github.com/webmproject/libwebp)**
  (BSD-3-Clause): the decoders the engine loads for JPEG and WebP input, both built from pinned sources into the image by
  `scripts/prepare.sh`.
- **[FFmpeg](https://ffmpeg.org/)** (LGPL-2.1) and **libtfvideo** (TensorFold's `zig/src/video/tf_video.c`, Apache-2.0): the
  decoder behind `VIDEO=1`, at the release TensorFold pins and built by TensorFold's own `tools/zig/build_ffmpeg.sh`. Kept off
  the server's probe paths, so an image built for `VIDEO=0` never links it.
- **[PDFium](https://pdfium.googlesource.com/pdfium)** (BSD-3-Clause) as shipped by
  **[pypdfium2](https://pypdfium2.readthedocs.io/)** (pypdfium2 contributors): the `libpdfium.so` the image installs for
  `PDF=1`, pinned to pypdfium2 5.14.0's aarch64 wheel by SHA-256 in `scripts/config.sh`, with the wheel's own license
  files copied into the image. Loaded only when the server runs `--vision --vision-pdf`.
- The base image also carries **[PyAV](https://github.com/PyAV-Org/PyAV)** (BSD-3-Clause) with its bundled
  **[FFmpeg](https://ffmpeg.org/)** libraries (LGPL), and **[Pillow](https://python-pillow.org/)** (MIT-CMU). See [NOTICE](NOTICE).
- **[Hugging Face Hub](https://huggingface.co/)**: model hosting, the `hf` CLI and `huggingface_hub` (Apache 2.0), and
  the [safetensors](https://github.com/huggingface/safetensors) format (Apache 2.0) the checkpoint ships in.
- **[Docker](https://www.docker.com/)** and the
  **[NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit)** (Apache 2.0): running the server
  on the GPU in a container.
- **[GitHub Container Registry](https://ghcr.io)**: hosting the prebuilt image, when one is published.

## Hardware

- **[NVIDIA DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)** (GB10 Grace Blackwell,
  128 GB unified memory): the hardware used for the [Qwen4 benchmarks](docs/qwen4-fp8.md).

If you believe something here is missing or credited wrongly, please open an issue.
