FROM docker.io/lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf

# sojufx's Hy4.1-flash NVFP4 kit for one DGX Spark (build.sh + docker/Dockerfile), done once at image build. Its parts are those of the
# creator's Mistral 5 Nano kit: the public lmsysorg/sglang arm64 image its Dockerfile names (BASE_IMAGE, by digest) for its CUDA 13.0
# toolkit and Python environment (/opt/sglang); PyTorch 2.14.0+cu132 and the fork's requirements/cuda.txt; the aarch64 vLLM wheel
# (WHEEL_COMMIT; sha256-checked here); Mistral's NemoChonk vLLM fork at the commit build.sh checks out (FORK_COMMIT; a digest-checked
# codeload archive instead of a git clone) with the kit's patches/hy41-spark.diff applied and its Python sources laid over the wheel;
# and FlashInfer 0.7.6.post1 patched by scripts/patch-flashinfer.py, with its CUTLASS fused-MoE module prebuilt for sm_121a in the
# kit's environment. The creator measured this model on an image made with the Mistral 5 Nano kit's steps, so the requirements resolve
# against PyPI as of 2026-12-17T21:47:25Z, the time that kit first pinned them (uv --exclude-newer): later releases cannot change the
# build. The kit builds and serves as root, so the prebuilt module lands in root's
# FlashInfer cache; prebuild-moe.py places it at FlashInfer's packaged AOT path, which FlashInfer loads before any cache, so the
# non-root runtime on a read-only root loads it instead of compiling it with the model in memory. We add the Vonk launcher, the shared
# media download step and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/sojufx/Hy4.1-flash-NVFP4-DGX-Spark" \
      org.opencontainers.image.revision="9ce86463434abe716017183b9f2deea2836c9d51" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV VIRTUAL_ENV=/opt/sglang PATH=/opt/sglang/bin:$PATH

ARG NEMOCHONK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG NEMOCHONK_ARCHIVE_SHA256=0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea
ARG WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
ARG VLLM_WHEEL=vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl
ARG VLLM_WHEEL_SHA256=580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a

COPY patches/hy41-spark.diff /opt/vonk/build/
RUN mkdir -p /opt/vonk/build/engine \
    && curl -fsSL "https://codeload.github.com/mistral/Mistral5-NemoChonk-Preview/tar.gz/${NEMOCHONK_COMMIT}" -o /tmp/nemochonk.tar.gz \
    && echo "${NEMOCHONK_ARCHIVE_SHA256}  /tmp/nemochonk.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/nemochonk.tar.gz --strip-components=1 -C /opt/vonk/build/engine \
    && rm /tmp/nemochonk.tar.gz \
    && cd /opt/vonk/build/engine \
    && git apply /opt/vonk/build/hy41-spark.diff \
    && curl -fsSL "https://wheels.vllm.ai/${WHEEL_COMMIT}/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl" -o "/tmp/${VLLM_WHEEL}" \
    && echo "${VLLM_WHEEL_SHA256}  /tmp/${VLLM_WHEEL}" | sha256sum -c - \
    && uv pip install --python /opt/sglang/bin/python \
         --index https://download.pytorch.org/whl/cu132 --index-strategy unsafe-best-match \
         'torch==2.14.0+cu132' 'torchvision==0.29.2' 'torchaudio==2.11.1' \
    && uv pip install --python /opt/sglang/bin/python --exclude-newer 2026-12-17T21:47:25Z \
         -r /opt/vonk/build/engine/requirements/cuda.txt \
         "/tmp/${VLLM_WHEEL}" \
    && rm "/tmp/${VLLM_WHEEL}" \
    && cp -a /opt/vonk/build/engine/vllm/. "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm/" \
    && rm -rf /opt/vonk/build/engine

# FlashInfer's CUTLASS NVFP4 fused MoE for sm_121a, patched by the kit's script.
COPY scripts/patch-flashinfer.py /opt/vonk/build/patch-flashinfer.py
COPY prebuild-moe.py /opt/vonk/build/prebuild-moe.py
COPY scan-sm121.py /opt/vonk/build/scan-sm121.py
ENV CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST=12.1 FLASHINFER_CUDA_ARCH_LIST=12.1a MAX_JOBS=2
RUN python /opt/vonk/build/patch-flashinfer.py \
    && python /opt/vonk/build/prebuild-moe.py \
    && python /opt/vonk/build/scan-sm121.py --require "$(cat /opt/vonk/build/moe-module-path)"
# The same scan over every native extension of the vLLM wheel. Required to carry a loadable image are the ones this launch runs:
# _C_stable_libtorch, _moe_C_stable_libtorch (the experts' router) and _vllm_fa2_C (the vision encoder's attention). Left out are the
# ones the wheel ships without code for the Spark, which Hy4.1 flash does not use on it: _flashmla_C, _flashmla_extension_C and
# _deepselect_C (sm_100a at most), _vllm_fa3_C (sm_90a) and _flashkda_C (sm_120a at most). A new extension is scanned too.
RUN set -eu; \
    vllm="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm"; \
    others="$(find "$vllm" -name '*.so' ! -name '_C_stable_libtorch.*' ! -name '_moe_C_stable_libtorch.*' ! -name '_vllm_fa2_C.*' \
        ! -name '_flashmla_C.*' ! -name '_flashmla_extension_C.*' ! -name '_deepselect_C.*' ! -name '_vllm_fa3_C.*' ! -name '_flashkda_C.*')"; \
    python /opt/vonk/build/scan-sm121.py --require "$vllm/_C_stable_libtorch.abi3.so" --require "$vllm/_moe_C_stable_libtorch.abi3.so" \
        --require "$vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so" $others
COPY cap-vllm-media.py /opt/vonk/build/cap-vllm-media.py
RUN python /opt/vonk/build/cap-vllm-media.py

COPY chat_template.jinja /opt/vonk/hy41-chat-template.jinja
COPY verify-runtime.py /opt/vonk/build/verify-runtime.py
COPY --chmod=0755 vllm /opt/vonk/bin/vllm
RUN python /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build /root/.cache/flashinfer \
    && chmod 0644 /opt/vonk/hy41-chat-template.jinja \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

# The kit's start.sh sets this folder; the platform refuses the name in a Recipe.
ENV VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR=/outputs/cache/autotune
USER 10001:10001
ENTRYPOINT []
