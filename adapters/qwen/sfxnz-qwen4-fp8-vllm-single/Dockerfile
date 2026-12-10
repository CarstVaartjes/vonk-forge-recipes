# sfxnz's Qwen4-35B-A3B-FP8 vLLM kit for one DGX Spark (sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark at commit 2243eea5,
# Apache-2.0 with MIT parts, see NOTICE). The kit publishes no image: run.sh builds its Dockerfile on first launch as the
# local tag qwen4-35b-a3b-fp8-vllm-1x-spark:t2. This Dockerfile repeats that build step for step on the same base, the
# kit's FROM vllm/vllm-openai:qwen4-arm64-cu132 pinned by its linux/arm64 digest: the four bring-up patches (vLLM PRs
# #66787, #71874, #71743, #54912) and the two tier-1 patches (#71367, the sm_121 2048-wide skinny GEMM plans and the HC
# up/gate mix) applied to the image's vLLM with patch -p1, the kit's runtime hooks under /opt/qwen4/hooks (loaded by a
# .pth file at interpreter start; each behaviour is switched by its QWEN4_* variable), its kernels under
# /opt/qwen4/kernels with the native PLE AIO reader compiled by gcc, and the kit's own import check (its first five
# lines are joined into one, the only change: the catalog's Dockerfile reader takes a line starting with from as an
# instruction; Python sees the same one-line program). patches/, kernels/,
# microbench/common.py, LICENSE and NOTICE are vendored byte for byte. The layer on top adds the Vonk launcher, the
# writable cache paths (the kit's run.sh points the same variables at its JIT cache volume) and the non-root user.
# Base: the linux/arm64 image vllm/vllm-openai:qwen4-arm64-cu132, by digest.
FROM vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67

LABEL org.opencontainers.image.source="https://github.com/sfxnz/Qwen4-35B-A3B-FP8-vLLM-DGX-Spark" \
      org.opencontainers.image.revision="2243eea5069657af8cadf374a39fd8982c4da78d" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT" \
      io.vonk.vllm.build-commit="f247de72ba79b767ef778ec3b8ae042f77f56c13"

COPY patches/bringup/ /tmp/bringup_patches/
COPY patches/tier1/0005-pr71367-sm120-fp8-moe-triton.patch patches/tier1/0006-sm121-2048-skinny-gemm-and-hc-up-gate-mix.patch /tmp/tier1_patches/
COPY patches/tier1/qwen4_odirect_loader.py patches/tier1/qwen4_startup_zygote.py patches/tier1/qwen4_site_hooks.py /opt/qwen4/hooks/
COPY kernels/ /opt/qwen4/kernels/
COPY microbench/common.py /opt/qwen4/microbench/common.py
COPY LICENSE NOTICE /opt/vonk/licenses/sfxnz-qwen4-fp8-vllm/

RUN set -eu \
    && if ! command -v patch >/dev/null 2>&1; then \
         apt-get update && apt-get install -y --no-install-recommends patch && rm -rf /var/lib/apt/lists/*; \
       fi \
    && VLLM_PKG_PARENT="$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))')" \
    && SITE_DIR="$(python3 -c 'import site; print(site.getsitepackages()[0])')" \
    && cd "$VLLM_PKG_PARENT" \
    && for p in /tmp/bringup_patches/*.patch /tmp/tier1_patches/*.patch; do \
         echo "Applying $p ..." && patch -p1 --batch --forward -i "$p"; \
       done \
    && rm -rf /tmp/bringup_patches /tmp/tier1_patches \
    && gcc -O3 -std=c11 -pthread -shared -fPIC \
         /opt/qwen4/kernels/ple_aio_native.c -o /opt/qwen4/kernels/ple_aio_native.so \
    && printf '/opt/qwen4/hooks\nimport qwen4_site_hooks; qwen4_site_hooks.bootstrap()\n' \
         > "${SITE_DIR}/qwen4_site_hooks.pth" \
    && python3 -c '\
import vllm, qwen4_site_hooks, qwen4_odirect_loader; from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel, Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration; from vllm.models.qwen4_exp.nvidia.low_latency_gemm import QWEN4_EXP_SM121_GEMM_PLANS; from vllm.model_executor.models.interfaces import supports_eagle3, EagleModelMixin; from vllm.v1.worker.gpu.spec_decode.dflash2.config import DFlash2SpeculatorConfig; \
assert issubclass(Qwen4ExpModel, EagleModelMixin), "Qwen4ExpModel must inherit EagleModelMixin"; \
assert supports_eagle3(Qwen4ExpForCausalLM), "Qwen4ExpForCausalLM must support eagle3"; \
assert supports_eagle3(Qwen4ExpForConditionalGeneration), "Qwen4ExpForConditionalGeneration must support eagle3"; \
assert "draft_lm_head_quantization" in DFlash2SpeculatorConfig.supported_options; \
assert (248320, 2048) in QWEN4_EXP_SM121_GEMM_PLANS, "2048-width SM121 skinny GEMM plan missing"; \
assert (12288, 2048) in QWEN4_EXP_SM121_GEMM_PLANS, "GDN QKVZ SM121 skinny GEMM plan missing"; \
qwen4_site_hooks._register_t21_custom_ops(); \
print("Tier 1 + Tier 2 opt-in image verification PASSED:", vllm.__version__)'

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /opt/vonk/bin \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache \
    && printf '%s\n' '#!/bin/sh' 'set -eu' 'mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$DG_JIT_CACHE_DIR" "$CUTE_DSL_CACHE_DIR" "$B12X_COMPILE_CACHE_DIR" "$UV_CACHE_DIR"' 'exec vllm "$@"' > /opt/vonk/bin/vllm \
    && chmod 0755 /opt/vonk/bin/vllm

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    DG_JIT_CACHE_DIR=/outputs/cache/deepgemm \
    CUTE_DSL_CACHE_DIR=/outputs/cache/cutedsl \
    B12X_COMPILE_CACHE_DIR=/outputs/cache/b12x \
    UV_CACHE_DIR=/outputs/cache/uv

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
