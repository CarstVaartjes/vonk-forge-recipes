# Reederey87's DeepSeek-V4.1-Flash-1214 TrellisMX 2.65 bpw Flare kit (dsv41-trellismx-flare-2x-dgx-spark, Apache-2.0):
# serves Local Inference Lab's pre-exported signed GB10 TP=2 core (gb10-tp2-cluster) with NVIDIA's official prebuilt
# Flare v0.7.11 arm64 release binary (no compilation, no Python runtime, no Ignition export).
#
# Both the release tarball and the extracted executable are verified against the SHA-256 digests pinned in the kit's
# windows/lil-gb10/window.conf and by GitHub's release asset digest. The publisher verification profile (publisher.json)
# is pinned verbatim from the checkpoint repository and verified by SHA-256.
ARG FLARE_VERSION=0.7.11
ARG FLARE_COMMIT=bf94837e48acaba844eea1718be6f32c2115d4c2
ARG FLARE_TGZ_SHA256=5aa3fb7c3846cd5a2a4089272b6e801f4279c750ed7ed1952f58391542b0943e
ARG FLARE_EXE_SHA256=9b33e6f245fbb3c82899fae957c2826cccf5c8deead7425a22f93c4728e1b358
ARG PUBLISHER_JSON_SHA256=4ff839ee27c45bf97b479146e75ee226f152f65d24533a73b0b3af618c4838ad

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG FLARE_VERSION
ARG FLARE_COMMIT
ARG FLARE_TGZ_SHA256
ARG FLARE_EXE_SHA256
ARG PUBLISHER_JSON_SHA256

LABEL org.opencontainers.image.source="https://github.com/Reederey87/dsv41-trellismx-flare-2x-dgx-spark" \
      org.opencontainers.image.revision="d13c8e8c4692f65ff51a94397ff58e005092a04d" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1" \
      io.vonk.flare-version="${FLARE_VERSION}" \
      io.vonk.flare-commit="${FLARE_COMMIT}" \
      io.vonk.flare-tgz-sha256="${FLARE_TGZ_SHA256}"

ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl ibverbs-providers libibverbs1 liburing2 rdma-core \
    && rm -rf /var/lib/apt/lists/*

# Official prebuilt NVIDIA Flare arm64 release binary, verified by tarball and binary SHA-256.
RUN mkdir -p /opt/flare/bin /opt/vonk/licenses/flare \
    && curl -fsSL --retry 3 -o /tmp/flare.tgz \
        "https://github.com/NVIDIA/hyperflare-inference/releases/download/v${FLARE_VERSION}/flare-linux-arm64.tgz" \
    && echo "${FLARE_TGZ_SHA256}  /tmp/flare.tgz" | sha256sum -c - \
    && tar -xzf /tmp/flare.tgz -C /tmp \
    && echo "${FLARE_EXE_SHA256}  /tmp/flare/flare" | sha256sum -c - \
    && install -m 0755 /tmp/flare/flare /opt/flare/bin/flare \
    && cp -r /tmp/flare/LICENSE /tmp/flare/NOTICE /tmp/flare/THIRD_PARTY_NOTICES.md /tmp/flare/licenses /opt/vonk/licenses/flare/ \
    && rm -rf /tmp/flare /tmp/flare.tgz \
    && ! ldd /opt/flare/bin/flare | grep "not found" | grep -v -e libcuda.so -e libnvidia -e libnvcuvid \
    && /opt/flare/bin/flare --version

COPY publisher.json /opt/vonk/lil-publisher.json
COPY licenses/ /opt/vonk/licenses/kit/
COPY --chmod=0755 flare-serve /opt/vonk/bin/flare-serve
RUN echo "${PUBLISHER_JSON_SHA256}  /opt/vonk/lil-publisher.json" | sha256sum -c - \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && chmod -R a+rX /opt/vonk /opt/flare

ENV HF_HUB_OFFLINE=1 TMPDIR=/outputs/cache/tmp CUDA_CACHE_PATH=/outputs/cache/cuda
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
