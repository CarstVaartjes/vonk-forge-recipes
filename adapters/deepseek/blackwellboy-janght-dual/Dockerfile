# Blackwellboy's Ocean's 12 B.E. (Blackwellboy/dsv41-1214-oceans12-be): dealignai's uncensored DeepSeek-V4.1-Flash-1214 JANGHT 3.0
# on two DGX Sparks with a tuned build of jjang-ai's janght-cuda engine (MIT): libds41j.so (the ds41j CUDA engine), ds41j_pack
# (the packer that cuts one share per Spark from the Hugging Face checkpoint), ds41j_worker (rank 1) and ds41-serve (rank 0's
# OpenAI/Anthropic server, which janght-cuda derives from knapcio's ds41-fast, MIT).
#
# The creator ships no source for his build and no image: the prebuilt aarch64 CUDA 13 files are one archive in his repository,
# engine/oceans12-engine.tar.gz, which his install.sh checks against engine/engine.sha256 and unpacks. This does the same: it
# fetches the repository's codeload archive at the pinned commit, checks it by sha256, checks the engine archive inside against
# the creator's digest, and installs the four files with the creator's licence texts and notice. A build-time sm_121 kernel scan
# follows (scan-sm121.py), and the final stage refuses a missing shared library (ldd).
# Fetch stage: the CUDA 13.0.2 devel image (cuobjdump, for the scan), by digest. Base: nvcr.io/nvidia/cuda 13.0.2 runtime (ubuntu24.04: the binaries need glibc 2.38; cudart and cuBLASLt 13 are in the image,
# the driver library comes from the host), its linux/arm64 image by digest. libibverbs1 + ibverbs-providers: the engine links
# libibverbs for its RoCE transport over the two ConnectX-7 rails (install.sh requires both); python3: the start meeting.
# Thin layer on top: the Vonk placement wrapper (janght-serve), the start meeting (chunk_meet.py) and the non-root user.
ARG OCEANS12_COMMIT=5848264307ae4406b1475ad937dd01ba64b45523
ARG OCEANS12_ARCHIVE_SHA256=05fcd1150246283bccfb1e5501f2160ed4a768119cac995eac01ce868930e112
ARG OCEANS12_ENGINE_SHA256=e8e817b2bc246d2a0620e179ac1ba067daeb6da1562105d78d4b38ae3ad35227

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS engine
ARG OCEANS12_COMMIT
ARG OCEANS12_ARCHIVE_SHA256
ARG OCEANS12_ENGINE_SHA256
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/*
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL --retry 3 "https://codeload.github.com/Blackwellboy/dsv41-1214-oceans12-be/tar.gz/${OCEANS12_COMMIT}" \
        -o /tmp/oceans12.tar.gz \
    && echo "${OCEANS12_ARCHIVE_SHA256}  /tmp/oceans12.tar.gz" | sha256sum -c - \
    && mkdir -p /src /opt/janght \
    && tar -xzf /tmp/oceans12.tar.gz -C /src --strip-components=1 \
    && rm /tmp/oceans12.tar.gz \
    && grep -q "^${OCEANS12_ENGINE_SHA256}  oceans12-engine.tar.gz\$" /src/engine/engine.sha256 \
    && echo "${OCEANS12_ENGINE_SHA256}  /src/engine/oceans12-engine.tar.gz" | sha256sum -c - \
    && tar -xzf /src/engine/oceans12-engine.tar.gz -C /opt/janght \
    && for f in ds41-serve ds41j_pack ds41j_worker libds41j.so; do test -f "/opt/janght/$f"; done \
    && chmod 0755 /opt/janght/ds41-serve /opt/janght/ds41j_pack /opt/janght/ds41j_worker /opt/janght/libds41j.so
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine's device code must carry an image
# a GB10 loads.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require /opt/janght/libds41j.so

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG OCEANS12_COMMIT
ARG OCEANS12_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/Blackwellboy/dsv41-1214-oceans12-be" \
      org.opencontainers.image.revision="${OCEANS12_COMMIT}" \
      org.opencontainers.image.licenses="NOASSERTION" \
      io.vonk.source-archive-sha256="${OCEANS12_ARCHIVE_SHA256}" \
      io.vonk.janght-cuda.source="https://github.com/jjang-ai/janght-cuda" \
      ai.vonkforge.runtime-interface="v1"
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=engine /opt/janght/ /opt/janght/
COPY --from=engine /src/NOTICE.md /src/licenses/ds41-fast.txt /src/licenses/janght-cuda.txt \
     /src/licenses/webp-reader.txt /usr/share/doc/oceans12/
# libcuda (the driver) comes from the host at run time; ds41j_worker finds libds41j.so through LD_LIBRARY_PATH, as the creator
# starts it.
RUN ! LD_LIBRARY_PATH=/opt/janght ldd /opt/janght/libds41j.so /opt/janght/ds41-serve /opt/janght/ds41j_worker \
      /opt/janght/ds41j_pack | grep "not found" | grep -v -e libcuda.so -e libnvidia
# The Model revision the creator's kit pins (kit-lock.json, generated). In the image because janght-serve keeps its packs in the
# platform's cache, which is keyed on the image and not on the Model: another revision never meets this one's packs.
COPY --chmod=0644 kit-lock.json /opt/vonk/kit-lock.json
COPY --chmod=0755 janght-serve /opt/vonk/bin/janght-serve
COPY --chmod=0644 chunk_meet.py /opt/vonk/bin/chunk_meet.py

ENV PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
