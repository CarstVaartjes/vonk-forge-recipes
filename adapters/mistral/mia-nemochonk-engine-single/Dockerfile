# MiaAI-Lab's nemochonk-engine v1.03 (Apache-2.0): a C++ and CUDA 13 inference engine for Mistral's NemoChonk Nano 95B-A7B
# Preview on one DGX Spark, with a small Python server for the OpenAI-compatible API. The creator publishes no image, so this
# builds the creator's docker/Dockerfile from the pinned commit: the same two CUDA 13.3.1 bases, by digest, and
# `make TARGET=spark` (sm_121a only) for the engine and the shared-memory library.
# Differences from it: the source comes from the commit's archive, checked by sha256; the Python packages are hash-locked
# at the commit's date (requirements.in) and leave out huggingface_hub, which only the weight download uses; the
# creator's entrypoint is started by nemochonk-serve.
# Source: https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/tree/771f3318552337db2d72003996c1f6b4ac14e70e
ARG NEMOCHONK_COMMIT=771f3318552337db2d72003996c1f6b4ac14e70e
ARG NEMOCHONK_ARCHIVE_SHA256=2aa65872420e06def3cb619e8e096b5e929f2daae7fe601c3bae937575543121

FROM docker.io/nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:4ff859525f99de5782aa73607ce24219b07dddd48d12b97c1c301d7e1cfb0a87 AS build
ARG NEMOCHONK_COMMIT
ARG NEMOCHONK_ARCHIVE_SHA256
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl g++ gcc make \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
RUN curl -fsSL --retry 3 -o /tmp/nemochonk.tar.gz "https://codeload.github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark/tar.gz/${NEMOCHONK_COMMIT}" \
    && echo "${NEMOCHONK_ARCHIVE_SHA256}  /tmp/nemochonk.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/nemochonk.tar.gz --strip-components=1 \
    && rm /tmp/nemochonk.tar.gz
RUN make -j8 TARGET=spark build/nemochonk_engine build/libnc_shm.so \
    && cuobjdump --list-elf build/nemochonk_engine | grep sm_121

FROM docker.io/nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:63da350831208559df18c7b8f3e0d5d1c984eaa815cdde690aacd6606cd0cb11
LABEL org.opencontainers.image.title="nemochonk-engine for one DGX Spark" \
      org.opencontainers.image.version="1.03" \
      org.opencontainers.image.source="https://github.com/MiaAI-Lab/NemoChonk-Nano-Mistral-5-Nano-DGX-RTX-Spark" \
      org.opencontainers.image.revision="771f3318552337db2d72003996c1f6b4ac14e70e" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
# ca-certificates: the server fetches https image links with Python's own urllib.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/python -m pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.lock \
    && rm /tmp/requirements.lock
COPY --from=build /src/build/nemochonk_engine /src/build/libnc_shm.so /opt/nemochonk/build/
COPY --from=build /src/server/ /opt/nemochonk/server/
COPY --from=build /src/scripts/config.sh /src/scripts/build_pca_head.py /opt/nemochonk/scripts/
COPY --from=build --chmod=0755 /src/docker/entrypoint.sh /opt/nemochonk/docker/entrypoint.sh
COPY --from=build /src/LICENSE /usr/share/doc/nemochonk-engine/LICENSE
RUN ! ldd /opt/nemochonk/build/nemochonk_engine /opt/nemochonk/build/libnc_shm.so | grep "not found" | grep -v -e libcuda.so -e libnvidia
# When one of these imports fails, the server falls back to a tokenizer without tools or reasoning levels; here it fails the build.
RUN cd / && /opt/venv/bin/python -c "import cv2, numpy, PIL; from mistral_common.protocol.instruct.request import ModelSettings; from mistral_common.tokens.tokenizers.mistral import MistralTokenizer"
COPY --chmod=0755 nemochonk-serve /opt/vonk/bin/nemochonk-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
# The creator's image settings; NC_NO_LOCAL skips the host's .env and local.sh.
ENV PATH="/opt/venv/bin:${PATH}" PY_BIN=/opt/venv/bin/python PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 NC_NO_LOCAL=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
