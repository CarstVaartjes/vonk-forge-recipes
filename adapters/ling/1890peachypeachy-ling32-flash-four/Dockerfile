FROM vllm/vllm-openai@sha256:970ed99c193651b8507e4caa21baa1af6ef5fa05e74eaaa52ececfa263d9d53e

# 1890peachypeachy's tuned Ling 3.2 Flash kit for four DGX Sparks, in the setup it recommends (launch-v12-sparknet.sh). The
# kit builds docker/Dockerfile.sparknet on the vLLM nightly vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219
# and mounts three patched vLLM files over site-packages. Here, on that image by digest:
#   * the three patches (patches/*.patch, the ones patches/prepare.sh applies) are applied at build time, each file checked
#     by sha256 before and after. The kit's FlashKDA patch is not carried: prepare.sh leaves it out and the creator rejected it;
#   * SparkNet v0.6.0 is installed from a digest-checked archive instead of a clone, with the kit's vLLM plugin.
# We add the Vonk launcher, its peer watchdog and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/1890peachypeachy/Ling-3.2-flash-NVFP4-4x-DGX-Spark-Tuned" \
      org.opencontainers.image.revision="acdac024f29293dfac5fea0af3273ef56d40b02c" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

ARG SPARKNET_COMMIT=b01f350d061a6434c2186df73fa568ab4a9e4aa0
ARG SPARKNET_ARCHIVE_SHA256=7cb96b4d9bd1946e17422b53d03e78515ce755e81d9bbc2cf6fc84c9beabcda0

COPY patches/fp8_nvfp4a16.patch patches/triton_decode_attention.patch patches/extensible_kv_cache.patch /opt/vonk/build/patches/
COPY apply-patches.py /opt/vonk/build/apply-patches.py
RUN python3 /opt/vonk/build/apply-patches.py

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

COPY LICENSE /opt/vonk/licenses/LICENSE
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY --chmod=0755 vllm-wrapper /opt/vonk/bin/vllm
COPY verify-runtime.py /opt/vonk/build/verify-runtime.py

# The proxy library is compiled here, into the directory the recipe's SPARKNET_ROCE_CACHE_DIR names: the image is read-only
# at run time.
RUN SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce LING32_SPARKNET=1 python3 /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
