# Blackwellboy/qwen4-be-spark (Apache-2.0) at
# https://github.com/Blackwellboy/qwen4-be-spark/tree/9e5558888bba3e668981abf6d7922681868fa979: one-user Qwen4 35B-A3B BE
# on one DGX Spark with Basalt (jesdga95/basalt, MIT).
#
# The creator publishes no image and no binary, so this runs the kit's build.sh steps: Basalt at the commit the script
# checks out (1a2f6c94) with the kit's four patches, the qwen4exp model only, for sm_121, on CUDA 13.0 (the creator's
# toolkit), and a venv from Basalt's own requirements.txt, hash-locked (requirements.in, requirements.lock). The kit and
# the engine come from their codeload archives by SHA-256; `git apply` replaces the script's `git am`, since an archive
# has no history, and Basalt's own test programs are not built (BUILD_TESTING=OFF). Thin layer on top: the entrypoint, the sm_121 kernel scan, the licence texts and the non-root user.
ARG KIT_COMMIT=9e5558888bba3e668981abf6d7922681868fa979
ARG KIT_ARCHIVE_SHA256=eae06af54995258001504636875e81fd0e3400168123ff38dc9ef68677e64256
ARG BASALT_COMMIT=1a2f6c94d4053392c27cb288e827cb287e972c19
ARG BASALT_ARCHIVE_SHA256=f59085cfd967ecb5159237bfa77a4c082100829f7ca52cbc0969a2193b300eca

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS engine
ARG KIT_COMMIT
ARG KIT_ARCHIVE_SHA256
ARG BASALT_COMMIT
ARG BASALT_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates cmake curl g++ git make python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/src/kit /opt/basalt \
    && curl -fsSL --retry 3 -o /tmp/kit.tar.gz "https://codeload.github.com/Blackwellboy/qwen4-be-spark/tar.gz/${KIT_COMMIT}" \
    && echo "${KIT_ARCHIVE_SHA256}  /tmp/kit.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/kit.tar.gz -C /opt/src/kit --strip-components=1 \
    && curl -fsSL --retry 3 -o /tmp/basalt.tar.gz "https://codeload.github.com/jesdga95/basalt/tar.gz/${BASALT_COMMIT}" \
    && echo "${BASALT_ARCHIVE_SHA256}  /tmp/basalt.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/basalt.tar.gz -C /opt/basalt --strip-components=1 \
    && rm /tmp/kit.tar.gz /tmp/basalt.tar.gz
# One tree, /opt/basalt, in both stages: the binaries ship to its bin/, and `basalt serve` runs the server and venv of
# the directory above its binary.
WORKDIR /opt/basalt
RUN git apply --verbose /opt/src/kit/patches/*.patch \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=121 \
         -DBUILD_TESTING=OFF \
    && cmake --build build -j"$(nproc)" \
    && test -x bin/basalt \
    && test -x bin/basalt-vision
COPY requirements.lock /opt/vonk-build/requirements.lock
RUN python3 -m venv /opt/basalt/.venv \
    && /opt/basalt/.venv/bin/pip install --no-deps --require-hashes --no-cache-dir -r /opt/vonk-build/requirements.lock \
    && /opt/basalt/.venv/bin/python -c "import jinja2, numpy, PIL, psutil, pypdf, regex, tqdm, yaml"
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md).
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require bin/basalt bin/basalt-vision

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG KIT_COMMIT
ARG KIT_ARCHIVE_SHA256
ARG BASALT_COMMIT
LABEL org.opencontainers.image.source="https://github.com/Blackwellboy/qwen4-be-spark" \
      org.opencontainers.image.revision="${KIT_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT" \
      io.vonk.source-archive-sha256="${KIT_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1" \
      basalt.ref="${BASALT_COMMIT}"
# python3 is the venv's interpreter.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=engine /opt/basalt/.venv /opt/basalt/.venv
COPY --from=engine --chmod=0755 /opt/basalt/bin/basalt /opt/basalt/bin/basalt-vision /opt/basalt/bin/
COPY --from=engine /opt/basalt/serve /opt/basalt/serve
COPY --from=engine /opt/basalt/tools /opt/basalt/tools
COPY --from=engine /opt/basalt/data /opt/basalt/data
COPY --from=engine /opt/basalt/LICENSE /opt/basalt/THIRD_PARTY_LICENSES /opt/basalt/
COPY --from=engine /opt/src/kit/LICENSE /opt/src/kit/patches/LICENSE-basalt-MIT /opt/basalt/licenses/qwen4-be-spark/
# libcuda comes from the host driver at run time; the base carries cudart and cuBLAS.
RUN ! ldd /opt/basalt/bin/basalt /opt/basalt/bin/basalt-vision | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 basalt-serve /opt/vonk/bin/basalt-serve

ENV PATH=/opt/basalt/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT ["/opt/vonk/bin/basalt-serve"]
