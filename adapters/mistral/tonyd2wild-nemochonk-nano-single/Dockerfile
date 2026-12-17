FROM vllm/vllm-omni@sha256:1d7eac304a83716f29254befd22426305bc4b34cec471f865507982d070014fe

# tonyd2wild's Mistral 5 Nano kit for one DGX Spark. Its scripts/install.sh, done once at image build:
# the vllm-omni nightly image the kit names (IMAGE= in scripts/common.sh, pinned here by its linux/arm64
# digest) for its torch 2.14.0+cu132 and FlashInfer 0.7.6.post1 with the sm121a JIT cache; Mistral's
# NemoChonk vLLM fork at the commit the kit's patches are made against (FORK_COMMIT=), taken as a
# digest-checked codeload archive instead of a git clone, so setuptools-scm is given the version a clone of
# that one-commit, untagged fork has; the kit's patches/all_patches.diff (GB10 on the Hopper MoE route,
# sparse MQA on sm_12x with the fused MTP draft graph, the Triton MoE activation, the smaller prompt-logprob
# chunk, and the online INT4/MXFP8/NVFP4 switches the launch sets); a venv over the image's packages
# (--system-site-packages); and the fork installed editable on vLLM's precompiled aarch64 CUDA 13.2
# kernels of the commit the model card pins (PRECOMPILED_COMMIT=), the wheel the cu132 index names for it,
# downloaded and sha256-checked first, with the kit's scripts/constraints.txt so pip keeps the image's
# versions. Nothing is compiled. We add the Vonk launcher and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark" \
      org.opencontainers.image.revision="dec2f58386269ba17d8b434a5ef7ed9596d71df9" \
      org.opencontainers.image.licenses="Apache-2.0"

ARG NEMOCHONK_COMMIT=16916ca8d880553d3fa46e40715654c1b6d2f2c3
ARG NEMOCHONK_ARCHIVE_SHA256=0dec3ad4ea08560fcd8283fc4952249267978dc712033d2f99f2f1d0f07729ea
ARG VLLM_PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2
ARG VLLM_PRECOMPILED_WHEEL=vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl
ARG VLLM_PRECOMPILED_WHEEL_SHA256=580cdc7b90b56f04fa707fa7a9bd03b9415faa99655034de06d788d24af5f65a

COPY patches/all_patches.diff /opt/vonk/build/all_patches.diff
COPY scripts/constraints.txt /opt/vonk/build/constraints.txt
COPY vonk-constraints.txt /opt/vonk/build/vonk-constraints.txt
COPY verify-runtime.py /opt/vonk/build/verify-runtime.py
COPY --chmod=0755 vllm /opt/vonk/bin/vllm

RUN mkdir -p /opt/nemochonk/src \
    && curl -fsSL "https://codeload.github.com/mistral/Mistral5-NemoChonk-Preview/tar.gz/${NEMOCHONK_COMMIT}" -o /tmp/nemochonk.tar.gz \
    && echo "${NEMOCHONK_ARCHIVE_SHA256}  /tmp/nemochonk.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/nemochonk.tar.gz --strip-components=1 -C /opt/nemochonk/src \
    && rm /tmp/nemochonk.tar.gz \
    && cd /opt/nemochonk/src \
    && git apply /opt/vonk/build/all_patches.diff \
    && curl -fsSL "https://wheels.vllm.ai/${VLLM_PRECOMPILED_COMMIT}/vllm-0.35.0rc1.dev1031%2Bg5443de9e9-cp311-abi3-manylinux_2_28_aarch64.whl" -o "/tmp/${VLLM_PRECOMPILED_WHEEL}" \
    && echo "${VLLM_PRECOMPILED_WHEEL_SHA256}  /tmp/${VLLM_PRECOMPILED_WHEEL}" | sha256sum -c - \
    && if command -v uv >/dev/null; then uv venv --seed --system-site-packages --python /usr/bin/python3 /opt/nemochonk/venv; \
       else python3 -m venv --system-site-packages /opt/nemochonk/venv; fi \
    && /opt/nemochonk/venv/bin/pip install --no-cache-dir "setuptools>=78.1.1,<81.0.0" "setuptools-rust>=1.9.0,<1.14" "setuptools-scm>=8" \
    && SETUPTOOLS_SCM_PRETEND_VERSION=0.1.dev1+g16916ca8d \
       VLLM_USE_PRECOMPILED=1 \
       VLLM_PRECOMPILED_WHEEL_LOCATION="/tmp/${VLLM_PRECOMPILED_WHEEL}" \
       VLLM_MAIN_CUDA_VERSION=13.2 \
       /opt/nemochonk/venv/bin/pip install --no-cache-dir -e . --no-build-isolation \
           -c /opt/vonk/build/constraints.txt -c /opt/vonk/build/vonk-constraints.txt \
    && rm "/tmp/${VLLM_PRECOMPILED_WHEEL}"

# scripts/serve.sh: the editable fork must win over the image's own vLLM, and the image's vllm-omni and
# LMCache plugins must not load.
ENV PYTHONPATH=/opt/nemochonk/src \
    VLLM_PLUGINS=""

RUN /opt/nemochonk/venv/bin/python /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
