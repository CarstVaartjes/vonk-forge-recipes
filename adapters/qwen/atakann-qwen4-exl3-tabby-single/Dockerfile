FROM nvcr.io/nvidia/pytorch@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="e84bc60172024aea72382f5a71844ae9fdbe5042" \
      org.opencontainers.image.licenses="MIT AND AGPL-3.0-only" \
      io.vonk.exllamav3.source="https://github.com/turboderp-org/exllamav3" \
      io.vonk.exllamav3.revision="cfb17699ac7a32108e6c60dd87b1c8b38c35e6e2" \
      io.vonk.tabbyapi.source="https://github.com/theroyallab/tabbyAPI" \
      io.vonk.tabbyapi.revision="9c601088440e225979cc217473a767878beb024b"

# atakann's images/exllamav3-tabby: ExLlamaV3 1.7.3 built for the GB10 (sm_121) in NGC PyTorch 26.07, with TabbyAPI as
# its OpenAI-compatible server. The base is the linux/arm64 manifest of the index digest the kit's Dockerfile names.
# The kit's build steps and pins are unchanged (the engine and TabbyAPI are the commit archives it downloads, and
# uvloop is added because TabbyAPI imports it but lists it for x86_64 only); this image adds the build-time sm_121
# scan, the runtime user and the launcher (the kit's entrypoint is `python3 main.py`, which an NGC image must replace
# with a shell script).
ARG EXL3=cfb17699ac7a32108e6c60dd87b1c8b38c35e6e2
ARG TABBY=9c601088440e225979cc217473a767878beb024b
ENV TORCH_CUDA_ARCH_LIST=12.1 MAX_JOBS=8
RUN mkdir -p /opt/exllamav3 && curl -fsSL https://github.com/turboderp-org/exllamav3/archive/$EXL3.tar.gz \
    | tar -xz --strip-components=1 -C /opt/exllamav3 \
 && pip install --no-cache-dir tokenizers rich typing_extensions safetensors ninja pillow pyyaml marisa_trie pydantic \
      "llguidance>=1.7.0" \
 && cd /opt/exllamav3 && pip install --no-cache-dir --no-build-isolation --no-deps . \
 && python3 -c "import exllamav3, exllamav3_ext, importlib.metadata as m; print('exllamav3', m.version('exllamav3'))"
RUN mkdir -p /opt/tabbyapi && curl -fsSL https://github.com/theroyallab/tabbyAPI/archive/$TABBY.tar.gz \
    | tar -xz --strip-components=1 -C /opt/tabbyapi \
 && pip install --no-cache-dir "fastapi-slim>=0.115" "pydantic>=2.11,<3" ruamel.yaml rich "uvicorn>=0.28.1" "jinja2>=3.1.0" \
      loguru "sse-starlette>=2.2.0" packaging "tokenizers>=0.21.0" numpy aiofiles aiohttp async_lru \
      "huggingface_hub>=0.32" psutil "httptools>=0.5.0" pillow requests setuptools uvloop

# patch-tabby-admin.py closes TabbyAPI's admin routes, which auth being off leaves open (see the script).
COPY patch-tabby-admin.py /tmp/patch-tabby-admin.py
RUN python3 /tmp/patch-tabby-admin.py /opt/tabbyapi && rm /tmp/patch-tabby-admin.py

# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the compiled exllamav3_ext this
# build adds is required to carry an image a GB10 loads. The base image's own kernels are not covered.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN cd /tmp \
    && python3 /opt/vonk-build/scan-sm121.py --require "$(python3 -c 'import torch, exllamav3_ext; print(exllamav3_ext.__file__)')" \
    && rm -rf /opt/vonk-build

COPY --chmod=0755 tabby-serve /opt/vonk/bin/exllamav3-serve
COPY LICENSE /opt/vonk/LICENSE.dgx-spark-recipes

RUN test -f /opt/tabbyapi/main.py \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache

ENV HF_HUB_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    CUDA_CACHE_PATH=/outputs/cache/cuda

WORKDIR /opt/tabbyapi
USER 10001:10001
ENTRYPOINT []
