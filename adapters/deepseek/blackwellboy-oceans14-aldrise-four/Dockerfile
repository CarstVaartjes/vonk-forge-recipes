# Blackwellboy's Ocean's 14 B.E. (Blackwellboy/dsv41-1214-oceans14-be): dealignai's uncensored DeepSeek-V4.1-Flash-1214 on four
# DGX Sparks with ALDRISE Engine DSV41 (Aldrise/aldrise-dsv41-spark, Apache-2.0), a C++17 and CUDA server for this one model with
# its own RoCE verbs mesh, plus one small fix of the kit (patches/token-id-space.patch).
#
# The kit publishes no image: install.sh builds the engine on the host. This is that build: the engine at the kit's ENGINE_REV,
# the kit's patch, `make all`, and the kit's own copy of the table packer, whose last disk flush is fatal (install.sh's sed, the
# same text; the build fails when it no longer applies). Both archives are pinned by commit and sha256. One flag differs:
# http_server.o is compiled for armv9-a (both core types of a GB10) and not with -march=native, which would follow the build host.
# Bases: nvcr.io/nvidia/cuda 13.0.2 devel and runtime (ubuntu24.04; the engine asks for CUDA 13), linux/arm64 by digest; cudart,
# cuBLAS and cuBLASLt come from the runtime image, the driver library from the host. A build-time sm_121 kernel scan follows
# (scan-sm121.py). Thin layer on top: the Vonk placement wrapper (oceans14-serve, oceans14-launch), the start gate, the peer
# watchdog and the non-root user.
ARG OCEANS14_COMMIT=169640ec545240102e7fa68d512ec5a3bac832ee
ARG OCEANS14_ARCHIVE_SHA256=9b252aed6c5e181b00fbc491d8ba5ff3558a75b0f3f9ba4b701af534673ed658
ARG ALDRISE_COMMIT=4a33fee1765e394ee517bd1fcc73297e848ee5af
ARG ALDRISE_ARCHIVE_SHA256=a02dac37157e6e4af4ef2da704a3e2329fb0c95b087b197a61f98b4b7531eafd

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS engine
ARG OCEANS14_COMMIT
ARG OCEANS14_ARCHIVE_SHA256
ARG ALDRISE_COMMIT
ARG ALDRISE_ARCHIVE_SHA256
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates curl g++ libibverbs-dev make patch python3 \
    && rm -rf /var/lib/apt/lists/*
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL --retry 3 "https://codeload.github.com/Blackwellboy/dsv41-1214-oceans14-be/tar.gz/${OCEANS14_COMMIT}" -o /tmp/kit.tar.gz \
    && echo "${OCEANS14_ARCHIVE_SHA256}  /tmp/kit.tar.gz" | sha256sum -c - \
    && curl -fsSL --retry 3 "https://codeload.github.com/Aldrise/aldrise-dsv41-spark/tar.gz/${ALDRISE_COMMIT}" -o /tmp/engine.tar.gz \
    && echo "${ALDRISE_ARCHIVE_SHA256}  /tmp/engine.tar.gz" | sha256sum -c - \
    && mkdir -p /src/kit /src/engine \
    && tar -xzf /tmp/kit.tar.gz -C /src/kit --strip-components=1 \
    && tar -xzf /tmp/engine.tar.gz -C /src/engine --strip-components=1 \
    && rm /tmp/kit.tar.gz /tmp/engine.tar.gz
WORKDIR /src/engine
# The driver is supplied by the host at run time; the build links against its stub.
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN patch -p1 --fuzz=0 < /src/kit/patches/token-id-space.patch \
    && sed -i 's/^\(\$(BUILD_DIR)\/http_server\.o: CXXFLAGS += \)-march=native$/\1-march=armv9-a/' Makefile \
    && grep -q '^\$(BUILD_DIR)/http_server\.o: CXXFLAGS += -march=armv9-a$' Makefile \
    && make -j"$(nproc)" CUDA_HOME=/usr/local/cuda SM_ARCH=sm_121a all \
    && test -x bin/aldrise_dsv41_v2
RUN sed 's|^    ::fdatasync(dst_fd);$|    if (::fdatasync(dst_fd) != 0) { std::perror("Error: the disk did not store the table"); ::close(dst_fd); ::close(src_fd); ::unlink(tmp_path); return false; }|' \
        tools/pack_engram.cpp > /src/pack_engram_checked.cpp \
    && grep -q 'did not store the table' /src/pack_engram_checked.cpp \
    && g++ -O3 -std=c++17 /src/pack_engram_checked.cpp -o bin/pack_engram_checked
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require bin/aldrise_dsv41_v2

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG OCEANS14_COMMIT
ARG OCEANS14_ARCHIVE_SHA256
ARG ALDRISE_COMMIT
ARG ALDRISE_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/Blackwellboy/dsv41-1214-oceans14-be" \
      org.opencontainers.image.revision="${OCEANS14_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.source-archive-sha256="${OCEANS14_ARCHIVE_SHA256}" \
      io.vonk.aldrise.revision="${ALDRISE_COMMIT}" \
      io.vonk.aldrise.archive-sha256="${ALDRISE_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
# libibverbs1 and ibverbs-providers: the engine's RoCE transport (mlx5 for the ConnectX-7 ports); python3: the preset reader, the
# start gate and the peer watchdog.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ibverbs-providers libibverbs1 python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=engine --chmod=0755 /src/engine/bin/aldrise_dsv41_v2 /src/engine/bin/pack_engram_checked /opt/aldrise/bin/
# The engine opens its small tables by relative path (assets/), and the kit names its presets the same way (configs/).
COPY --from=engine /src/engine/assets/cfmlp_1214_w1g.bin /src/engine/assets/cfmlp_1214_w58_b15.bin \
    /src/engine/assets/engram_tokmap.bin /src/engine/assets/vocab_lut_49152.bin /opt/aldrise/assets/
COPY --from=engine /src/engine/configs/golden_w72_flags.json /src/engine/configs/interactive_agent_flags.json /opt/aldrise/configs/
COPY --from=engine /src/engine/LICENSE /src/engine/NOTICE /opt/vonk/licenses/aldrise/
COPY --from=engine /src/kit/NOTICE.md /opt/vonk/licenses/oceans14/
# A shared library the runtime base lacks fails the image build; libcuda and libnvidia-* come from the host at run time.
RUN ! ldd /opt/aldrise/bin/aldrise_dsv41_v2 /opt/aldrise/bin/pack_engram_checked \
      | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 oceans14-serve oceans14-launch /opt/vonk/bin/
COPY start_gate.py peer_watch.py /opt/vonk/bin/

ENV PYTHONDONTWRITEBYTECODE=1
WORKDIR /opt/aldrise
USER 10001:10001
ENTRYPOINT []
