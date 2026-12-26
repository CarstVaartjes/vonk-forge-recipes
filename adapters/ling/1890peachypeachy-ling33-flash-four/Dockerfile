FROM vllm/vllm-openai@sha256:c4dfbecf12898f51f177e1dd12dcd4a2c30c2332ed22028078f2ed9a093689e5

# 1890peachypeachy's Ling 3.3 Flash kit for four DGX Sparks. Its launch-b12x-262k.sh runs a local image tag that is not
# published (ling33-sparknet:v1) with a pinned vLLM mounted over it; docs/HILLCLIMB.md names that vLLM
# (v0.36.0rc1.dev872+g999a4e760) and SparkNet v0.6.0. This file builds the same runtime from public parts:
#   * the base is vLLM's own nightly image 27 commits before that vLLM commit (nightly-22b45754; CUDA 13.2, Python 3.14). No
#     image exists for the commit itself, and the commits between change no requirement, so the base's torch, FlashInfer,
#     Humming and TileLang are the ones the commit pins;
#   * vLLM is the project's own aarch64 wheel of the commit, installed over the image's copy;
#   * patches/patch_fp8.py (the kit's, unchanged) teaches fp8.py the hybrid checkpoint's expert_dtype; it stops when the
#     source it expects is not there;
#   * SparkNet is installed as the creator's docker/Dockerfile.sparknet does it for Ling 3.2 Flash (the 3.3 kit sets the same
#     variables but carries no Dockerfile), from a digest-checked archive instead of a clone, with that kit's vLLM plugin.
# The kit's scripts/merge_fp8_trunk.py (unchanged) runs at the first start, through prepare_checkpoint.py. We add the Vonk
# launcher, its peer watchdog and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/1890peachypeachy/Ling-3.3-flash-NVFP4-4x-DGX-Spark-Tuned" \
      org.opencontainers.image.revision="952e99341b47fd245b3a43ca3c4d99096cecdd12" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

ARG VLLM_COMMIT=999a4e760afe903c0e887dbf1969166fb621f077
ARG VLLM_VERSION=0.36.0rc1.dev872+g999a4e760
ARG VLLM_WHEEL_SHA256=0685067ddeb1db2f3f5c09ab713e2cafbf6d1c6a744c351fef4316e1912c35be
ARG SPARKNET_COMMIT=b01f350d061a6434c2186df73fa568ab4a9e4aa0
ARG SPARKNET_ARCHIVE_SHA256=7cb96b4d9bd1946e17422b53d03e78515ce755e81d9bbc2cf6fc84c9beabcda0

RUN wheel="vllm-${VLLM_VERSION}-cp311-abi3-manylinux_2_28_aarch64.whl" \
    && curl -fsSL --retry 5 "https://wheels.vllm.ai/${VLLM_COMMIT}/$(echo "$wheel" | sed 's/+/%2B/')" -o "/tmp/$wheel" \
    && echo "${VLLM_WHEEL_SHA256}  /tmp/$wheel" | sha256sum -c - \
    && python3 -m pip install --no-cache-dir --no-index --no-deps --force-reinstall "/tmp/$wheel" \
    && rm "/tmp/$wheel"

# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md) over every native extension of the wheel.
# Required to carry a loadable image are the ones this launch runs: _C, _flashkda_C (the KDA layers' prefill) and _vllm_fa2_C
# (the vision encoder's attention). Left out are the ones the wheel ships without code for the Spark, which vLLM does not
# choose on it: _flashmla_C and _deepselect_C (sm_100f at most) and _vllm_fa3_C (sm_90a). A new extension is scanned too.
# Humming, TileLang and DeepGEMM kernels compile at run time and are not covered.
COPY scan-sm121.py /tmp/scan-sm121.py
RUN set -eu; \
    vllm="$(python3 -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')"; \
    others="$(find "$vllm" -name '*.so' ! -name '_C.abi3.so' ! -name '_flashkda_C.*' ! -name '_vllm_fa2_C.*' \
        ! -name '_flashmla_C.*' ! -name '_deepselect_C.*' ! -name '_vllm_fa3_C.*')"; \
    python3 /tmp/scan-sm121.py --require "$vllm/_C.abi3.so" --require "$vllm/_flashkda_C.abi3.so" \
        --require "$vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so" $others; \
    rm /tmp/scan-sm121.py

COPY patches/patch_fp8.py /opt/vonk/build/patch_fp8.py
RUN fp8="$(python3 -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')/model_executor/layers/quantization/fp8.py" \
    && python3 /opt/vonk/build/patch_fp8.py "$fp8" /tmp/fp8.py \
    && install -m 0644 /tmp/fp8.py "$fp8" \
    && rm /tmp/fp8.py

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libibverbs-dev \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 5 "https://codeload.github.com/christopherowen/dgx-spark-networking/tar.gz/${SPARKNET_COMMIT}" -o /tmp/sparknet.tar.gz \
    && echo "${SPARKNET_ARCHIVE_SHA256}  /tmp/sparknet.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/sparknet \
    && tar -xzf /tmp/sparknet.tar.gz --strip-components=1 --no-same-owner -C /opt/sparknet \
    && rm /tmp/sparknet.tar.gz \
    && python3 -m pip install --no-cache-dir --no-index --no-deps --no-build-isolation -e /opt/sparknet
COPY docker/pyproject.toml /opt/ling32_sparknet/pyproject.toml
COPY docker/ling32_sparknet /opt/ling32_sparknet/ling32_sparknet
RUN python3 -m pip install --no-cache-dir --no-index --no-deps --no-build-isolation -e /opt/ling32_sparknet

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

COPY LICENSE licenses/LICENSE.ling-3.2-kit /opt/vonk/licenses/
COPY scripts/merge_fp8_trunk.py /opt/vonk/kit/merge_fp8_trunk.py
COPY prepare_checkpoint.py /opt/vonk/bin/prepare_checkpoint.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY --chmod=0755 vllm-wrapper /opt/vonk/bin/vllm
COPY verify-runtime.py /opt/vonk/build/verify-runtime.py

# The proxy library is compiled here, into the directory the recipe's SPARKNET_ROCE_CACHE_DIR names: the image is read-only
# at run time.
RUN VLLM_VERSION="${VLLM_VERSION}" SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce LING32_SPARKNET=1 \
        python3 /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
