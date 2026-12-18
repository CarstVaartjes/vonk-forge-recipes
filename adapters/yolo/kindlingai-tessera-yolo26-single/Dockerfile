# KindlingAI's YOLO26 FP16 recipes for one DGX Spark (kindlingai/recipes at commit 7b2326aa, MIT, the directories
# https://github.com/kindlingai/recipes/tree/7b2326aa60d236748325c91538e0a267ea8c0d49/yolo26n/dgx-spark/1x/fp16-tessera
# and its yolo26s, yolo26m, yolo26l, yolo26x and yolo26s-pose siblings) run tesserax, tessera's Rust server, with the creator's
# recipe.toml of each size (task "detect") on Ultralytics' YOLO26 checkpoints in FP16, answering POST /v1/detect. The kit needs
# tesserax 0.7.6 or newer and patches nothing; this pins the promoted release image (tag latest, v0.8.8). This pins tessera's
# published release image ghcr.io/kindlingai/tessera, which the published-image follow moves. This layer adds each creator
# recipe.toml, byte for byte, at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the
# wrapper at the platform's launcher path (byte-identical to adapters/llm/kindlingai-tessera/tessera-serve), the licence
# texts and the non-root user. One image serves the six sizes: each recipe names its own kit recipe.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:d2322ef4ee8d5758767fbc9fa1dc27a4619ea92c9c8a3e231f51eff54fa3d60b

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="7b2326aa60d236748325c91538e0a267ea8c0d49" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY yolo26n/dgx-spark/1x/fp16-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/yolo26n-dgx-spark/recipe.toml
COPY yolo26s/dgx-spark/1x/fp16-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/yolo26s-dgx-spark/recipe.toml
COPY yolo26m/dgx-spark/1x/fp16-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/yolo26m-dgx-spark/recipe.toml
COPY yolo26l/dgx-spark/1x/fp16-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/yolo26l-dgx-spark/recipe.toml
COPY yolo26x/dgx-spark/1x/fp16-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/yolo26x-dgx-spark/recipe.toml
COPY yolo26s-pose/dgx-spark/1x/fp16-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/yolo26s-pose-dgx-spark/recipe.toml
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models mounts: the Model
# holds exactly one .pt file, which tesserax finds in the /models/target directory the wrapper passes.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
