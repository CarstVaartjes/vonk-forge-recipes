FROM docker.io/lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf

# sojufx's Mistral 5 Nano Lean kit for one DGX Spark (build.sh + docker/Dockerfile), done once at image build: the
# public lmsysorg/sglang arm64 image its Dockerfile names (BASE_IMAGE, by digest) for its CUDA 13.0 toolkit and
# Python environment (/opt/sglang); PyTorch 2.14.0+cu132 and the fork's requirements/cuda.txt; the aarch64 vLLM
# wheel the model card pins (WHEEL_COMMIT; sha256-checked here); Mistral's NemoChonk vLLM fork at the commit
# build.sh checks out (FORK_COMMIT; a digest-checked codeload archive instead of a git clone) with the kit's
# eleven patches/ applied in build.sh's order and its Python sources laid over the wheel; FlashInfer 0.7.6.post1 patched by
# scripts/patch-flashinfer.py and its CUTLASS fused-MoE module prebuilt for sm_121a with the kit's environment; the b12x
# decode MoE kernel patched by scripts/patch-flashinfer-b12x.py; and tuning/fp4-modules.json,
# tuning/draft-vocab-lean.json and tuning/draft-vocab-lean32k.json at /tuning, where the patched model reads them. The
# kit's sparse 4-bit expert kernel v2 (moe4/) is built as nemo_moe4. After applying all patches, _NEMO_TOKENS is
# lowered from 16 to 8 to match nvfp4-decode-kernels.diff's moe4 cutoff so FlashInfer CUTLASS experts never run on
# fork_stream for 9..16-token batches. The kit's sm_121a GDP CUDA, sparse column-major
# NVFP4 w2, and non-overlapped dense NVFP4 GEMV kernels (gdp_cuda/, sparse_w2/, dense_nvfp4/) are built as
# nemo_gdp_cuda, nemo_sparse_w2, and nemo_dense_nvfp4. The kit's 2-bit head screen (q2head/)
# is built (screen.so), and its screening weights are made from the checkpoint at the first start into /outputs/cache by
# the launcher, where /tuning/q2-head-g64-v1.pt links to them. The requirements resolve against PyPI as of
# 2026-12-17T21:47:25Z, the time of the kit commit that first pinned them (uv --exclude-newer), so later releases cannot change the build. The kit builds and serves as root, so the
# prebuilt module lands in root's FlashInfer cache; prebuild-moe.py places it at FlashInfer's packaged AOT path, which
# FlashInfer loads before any cache, so the non-root runtime on a read-only root loads it instead of compiling it on
# its first start. We add the Vonk launcher and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/sojufx/Mistral5-Nano-Lean-NVFP4-DGX-Spark" \
      org.opencontainers.image.revision="070089cee4e1580a3ce9917a6b0113d8d6d8cab7" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV VIRTUAL_ENV=/opt/sglang PATH=/opt/sglang/bin:$PATH

ARG NEMOCHONK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG NEMOCHONK_ARCHIVE_SHA256=0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea
ARG WHEEL_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
ARG VLLM_WHEEL=vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl
ARG VLLM_WHEEL_SHA256=580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a

COPY patches /opt/vonk/build/patches
RUN mkdir -p /opt/vonk/build/engine \
    && curl -fsSL "https://codeload.github.com/mistral/Mistral5-NemoChonk-Preview/tar.gz/${NEMOCHONK_COMMIT}" -o /tmp/nemochonk.tar.gz \
    && echo "${NEMOCHONK_ARCHIVE_SHA256}  /tmp/nemochonk.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/nemochonk.tar.gz --strip-components=1 -C /opt/vonk/build/engine \
    && rm /tmp/nemochonk.tar.gz \
    && cd /opt/vonk/build/engine \
    && git apply /opt/vonk/build/patches/nemochonk-sm121.diff \
    && git apply /opt/vonk/build/patches/gdp-adaptive-experts.diff \
    && git apply /opt/vonk/build/patches/sparse-experts.diff \
    && git apply /opt/vonk/build/patches/expert-overlap.diff \
    && git apply /opt/vonk/build/patches/prompt-reading.diff \
    && git apply /opt/vonk/build/patches/drafter-shortcut.diff \
    && git apply /opt/vonk/build/patches/tuned-drafter.diff \
    && git apply /opt/vonk/build/patches/decode-router.diff \
    && git apply /opt/vonk/build/patches/mtp-fast-hybrid.diff \
    && git apply /opt/vonk/build/patches/gdp-cuda.diff \
    && git apply /opt/vonk/build/patches/nvfp4-decode-kernels.diff \
    && python -c 'from pathlib import Path; p = Path("/opt/vonk/build/engine/vllm/models/mistral/mistral_large5/nvidia/routed_moe_overlap.py"); s = p.read_text(); old = "\n_NEMO_TOKENS = 16\n"; assert s.count(old) == 1, old; p.write_text(s.replace(old, "\n_NEMO_TOKENS = 8\n", 1))' \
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

# FlashInfer CUTLASS NVFP4 fused MoE for sm_121a, with Mistral's clamped squared-ReLU activation added.
COPY scripts/patch-flashinfer.py /opt/vonk/build/patch-flashinfer.py
COPY prebuild-moe.py /opt/vonk/build/prebuild-moe.py
COPY scan-sm121.py /opt/vonk/build/scan-sm121.py
ENV CUDA_HOME=/usr/local/cuda-13.0 TORCH_CUDA_ARCH_LIST=12.1 FLASHINFER_CUDA_ARCH_LIST=12.1a MAX_JOBS=2
RUN python /opt/vonk/build/patch-flashinfer.py \
    && python /opt/vonk/build/prebuild-moe.py \
    && python /opt/vonk/build/scan-sm121.py --require "$(cat /opt/vonk/build/moe-module-path)"
COPY scripts/patch-flashinfer-b12x.py /opt/vonk/build/patch-flashinfer-b12x.py
RUN python /opt/vonk/build/patch-flashinfer-b12x.py
COPY q2head /opt/vonk/build/q2head
RUN dest="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nemo_q2_head" \
    && mkdir -p "$dest" && cp /opt/vonk/build/q2head/*.py "$dest/" \
    && "$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_121a -shared -Xcompiler -fPIC /opt/vonk/build/q2head/screen.cu -o "$dest/screen.so" \
    && python /opt/vonk/build/scan-sm121.py --require "$dest/screen.so"
COPY moe4 /opt/vonk/build/moe4
RUN dest="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nemo_moe4" \
    && mkdir -p "$dest" && cp /opt/vonk/build/moe4/__init__.py "$dest/" \
    && "$CUDA_HOME/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w /opt/vonk/build/moe4/moe4.cu -o "$dest/libnemo_moe4.so" \
    && python /opt/vonk/build/scan-sm121.py --require "$dest/libnemo_moe4.so"
# Custom sm_121a GDP decode recurrence + RMSNormGated, sparse column-major NVFP4 w2, and non-overlapped dense NVFP4 GEMV.
COPY gdp_cuda /opt/vonk/build/gdp_cuda
COPY sparse_w2 /opt/vonk/build/sparse_w2
COPY dense_nvfp4 /opt/vonk/build/dense_nvfp4
RUN purelib="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
    && mkdir -p "$purelib/nemo_gdp_cuda" "$purelib/nemo_sparse_w2" "$purelib/nemo_dense_nvfp4" \
    && "$CUDA_HOME/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w /opt/vonk/build/gdp_cuda/nemo_gdp_cuda.cu -o "$purelib/nemo_gdp_cuda/libnemo_gdp_cuda.so" \
    && "$CUDA_HOME/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w /opt/vonk/build/sparse_w2/sparse_w2.cu -o "$purelib/nemo_sparse_w2/libsparse_w2.so" \
    && "$CUDA_HOME/bin/nvcc" -gencode arch=compute_121a,code=sm_121a -O3 -std=c++17 -shared -Xcompiler -fPIC,-w /opt/vonk/build/dense_nvfp4/nemo_dense_nvfp4.cu -o "$purelib/nemo_dense_nvfp4/libnemo_dense_nvfp4.so" \
    && python /opt/vonk/build/scan-sm121.py --require "$purelib/nemo_gdp_cuda/libnemo_gdp_cuda.so" \
    && python /opt/vonk/build/scan-sm121.py --require "$purelib/nemo_sparse_w2/libsparse_w2.so" \
    && python /opt/vonk/build/scan-sm121.py --require "$purelib/nemo_dense_nvfp4/libnemo_dense_nvfp4.so"
COPY tuning/fp4-modules.json tuning/draft-vocab-lean.json tuning/draft-vocab-lean32k.json /tuning/
RUN ln -s /outputs/cache/nemochonk/q2-head-g64-v1.pt /tuning/q2-head-g64-v1.pt

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

COPY verify-runtime.py /opt/vonk/build/verify-runtime.py
COPY --chmod=0755 vllm /opt/vonk/bin/vllm
RUN python /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build /root/.cache/flashinfer \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
