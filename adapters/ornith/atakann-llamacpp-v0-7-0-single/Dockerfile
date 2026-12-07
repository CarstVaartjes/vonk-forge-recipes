FROM docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:2396393dc8a031a6faf810894ec8e40c8d80e2a1177cfda0c2bf81acac9aa240

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's images/llama-cpp: llama.cpp v0.7.0 (commit 620d2225, 2026-10-15) built for the GB10 (sm_121, CUDA 13)
# on the same single-stage CUDA 13.0.3 devel image the kit names (pinned by its arm64 digest); the prebuilt
# server-cuda image (CUDA 12.8, up to sm_120) decoded Ornith-1.5-122B at 1.8 tok/s on the GB10. The kit clones the
# v0.7.0 tag; this image takes the same commit as a digest-checked codeload archive. An archive carries no build
# number, so the tag's build number is passed and the web UI (which CMake would otherwise fetch) is left out; the
# OpenAI API and /health serve without it. The kit's CMake flags are otherwise unchanged.
ARG LLAMA_COMMIT=620d2225cc436ab0b001e3200e590e3b286ef9ab
ARG LLAMA_ARCHIVE_SHA256=1d4a987d9bd048f6e93107e838026438df70fbde237fc0c69c63d600512b4bd9
RUN apt-get update && apt-get install -y --no-install-recommends cmake build-essential \
    libcurl4-openssl-dev ca-certificates curl python3 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/llama.cpp
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/${LLAMA_COMMIT}" -o /tmp/llama.tar.gz \
    && echo "${LLAMA_ARCHIVE_SHA256}  /tmp/llama.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/llama.tar.gz --strip-components=1 -C /opt/llama.cpp \
    && rm /tmp/llama.tar.gz
# -j 6: each CUDA template unit takes a few GB to compile. No GPU during the build, so
# libcuda.so.1 resolves at run time (llama.cpp's own .devops/cuda.Dockerfile flag).
RUN cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
      -DLLAMA_BUILD_NUMBER=11669 -DLLAMA_BUILD_COMMIT=${LLAMA_COMMIT} \
    && cmake --build build -j 6 --target llama-server \
    && test -x build/bin/llama-server \
    && ! ldd build/bin/llama-server | grep "not found" | grep -v -e libcuda.so -e libnvidia
# Build-time sm_121 kernel scan (scan-sm121.py, docs/recipe-authoring.md): the CUDA backend the server loads must
# carry code a GB10 can load.
COPY scan-sm121.py /opt/scan-sm121.py
RUN python3 /opt/scan-sm121.py --require "$(find build/bin -name 'libggml-cuda.so*' -type f | head -n 1)" \
    && rm /opt/scan-sm121.py

RUN groupadd --gid 10001 vonk \
    && useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home \
        --shell /usr/sbin/nologin vonk \
    && install --directory /opt/vonk/bin \
    && install --directory --owner 10001 --group 10001 /state \
    && ln -s /opt/llama.cpp/build/bin/llama-server /opt/vonk/bin/llama-server \
    && cp /opt/llama.cpp/LICENSE /opt/vonk/LICENSE.llama.cpp

ENV HOME=/state
WORKDIR /state
COPY LICENSE /opt/vonk/LICENSE.dgx-spark-recipes
USER 10001:10001
ENTRYPOINT []
