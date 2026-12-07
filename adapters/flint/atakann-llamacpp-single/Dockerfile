FROM docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:2396393dc8a031a6faf810894ec8e40c8d80e2a1177cfda0c2bf81acac9aa240

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT"

# atakann's images/llama-cpp-b12930: llama.cpp b12930 (2026-12-02), which reads Flint
# (FlintForCausalLM, ggml-org/llama.cpp#30928) and NVFP4 GGUF files, built for the GB10
# (sm_121, CUDA 13) on the same single-stage CUDA 13.0.3 devel image the kit names (pinned
# by its arm64 digest). The kit clones the b12930 tag; this image takes the same commit as a
# digest-checked codeload archive. A codeload archive carries no build number, so the build
# number is passed and the web UI (which CMake would otherwise fetch) is left out; the
# OpenAI API and /health serve without it. The kit's CMake flags are otherwise unchanged.
ARG LLAMA_COMMIT=7d58ebd90fb169f49ef5c55c953ef8c8e1413096
ARG LLAMA_ARCHIVE_SHA256=d6fcbd0e3e268563fcf7068776fdb1a49b7d33661b0f47813693e7054343f215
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
      -DLLAMA_BUILD_NUMBER=12930 -DLLAMA_BUILD_COMMIT=${LLAMA_COMMIT} \
    && cmake --build build -j 6 --target llama-server \
    && test -x build/bin/llama-server \
    && ! ldd build/bin/llama-server | grep "not found" | grep -v -e libcuda.so -e libnvidia
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): llama-server and every
# library of this build it loads (ldd) must carry an image a GB10 loads; libggml-cuda.so, which holds the
# CUDA kernels, is required to have device code. python3 (installed above) runs the scan.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require build/bin/libggml-cuda.so build/bin/llama-server \
        $(ldd build/bin/llama-server | awk '$3 ~ /^\/opt\/llama\.cpp\// {print $3}') \
    && rm -rf /opt/vonk-build

RUN groupadd --gid 10001 vonk \
    && useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home \
        --shell /usr/sbin/nologin vonk \
    && install --directory /opt/vonk/bin \
    && install --directory --owner 10001 --group 10001 /state \
    && ln -s /opt/llama.cpp/build/bin/llama-server /opt/vonk/bin/llama-server \
    && cp /opt/llama.cpp/LICENSE /opt/vonk/LICENSE.llama.cpp
COPY LICENSE /opt/vonk/LICENSE.dgx-spark-recipes

ENV HOME=/state
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
