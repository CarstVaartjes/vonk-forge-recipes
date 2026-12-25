# KindlingAI's YOLO26 FP16 recipes for one DGX Spark (kindlingai/recipes at commit cc790729, MIT, the directories
# https://github.com/kindlingai/recipes/tree/cc790729a8a9362835cd01d14b8dc043eadc4f8c/yolo26n and its yolo26s, yolo26m,
# yolo26l, yolo26x and yolo26s-pose siblings) run tesserax, tessera's Rust server, with the creator's v2 model
# definition (model.json and overlays.json of each size) (task "detect") on Ultralytics' YOLO26 checkpoints in FP16,
# answering POST /v1/detect. The kit needs tesserax 0.7.6 or newer and patches nothing; this pins the promoted release
# image (tag latest, v0.8.14). This pins tessera's published release image ghcr.io/kindlingai/tessera, which the
# published-image follow moves. This layer adds the creator's model.json and overlays.json of each model, byte for byte,
# at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's
# launcher path (byte-identical to adapters/_shared/ef2273c2-tessera-serve: tesserax renders the selection the recipe
# pins, its variant and components, into a recipe and serves it with the recipe's KV numbers), the licence texts and the
# non-root user. One image serves the six sizes: each recipe names its own kit recipe.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:f3fb1ba099db66ed9f3aa956be57da427d289cefeef28b1ddd78b4f7739a7328

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="cc790729a8a9362835cd01d14b8dc043eadc4f8c" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY yolo26n/model.json /opt/vonk/tessera/examples/recipes/yolo26n-dgx-spark/model.json
COPY yolo26n/overlays.json /opt/vonk/tessera/examples/recipes/yolo26n-dgx-spark/overlays.json
COPY yolo26s/model.json /opt/vonk/tessera/examples/recipes/yolo26s-dgx-spark/model.json
COPY yolo26s/overlays.json /opt/vonk/tessera/examples/recipes/yolo26s-dgx-spark/overlays.json
COPY yolo26m/model.json /opt/vonk/tessera/examples/recipes/yolo26m-dgx-spark/model.json
COPY yolo26m/overlays.json /opt/vonk/tessera/examples/recipes/yolo26m-dgx-spark/overlays.json
COPY yolo26l/model.json /opt/vonk/tessera/examples/recipes/yolo26l-dgx-spark/model.json
COPY yolo26l/overlays.json /opt/vonk/tessera/examples/recipes/yolo26l-dgx-spark/overlays.json
COPY yolo26x/model.json /opt/vonk/tessera/examples/recipes/yolo26x-dgx-spark/model.json
COPY yolo26x/overlays.json /opt/vonk/tessera/examples/recipes/yolo26x-dgx-spark/overlays.json
COPY yolo26s-pose/model.json /opt/vonk/tessera/examples/recipes/yolo26s-pose-dgx-spark/model.json
COPY yolo26s-pose/overlays.json /opt/vonk/tessera/examples/recipes/yolo26s-pose-dgx-spark/overlays.json
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The wrapper renders each selection the recipe launches with this image's tesserax and reads it back, as a start does (no
# GPU: the cpu backend only answers the hardware probe). An engine that does not render a selection, or not in the form
# the wrapper reads, fails this build; the serve flags are not tried.
RUN export HOME=/tmp/check XDG_CACHE_HOME=/tmp/check TESSERA_BACKEND=cpu \
    && /opt/vonk/bin/tessera-serve --recipe yolo26l-dgx-spark --variant 640 --check \
    && /opt/vonk/bin/tessera-serve --recipe yolo26m-dgx-spark --variant 640 --check \
    && /opt/vonk/bin/tessera-serve --recipe yolo26n-dgx-spark --variant 640 --check \
    && /opt/vonk/bin/tessera-serve --recipe yolo26s-dgx-spark --variant 640 --check \
    && /opt/vonk/bin/tessera-serve --recipe yolo26s-pose-dgx-spark --variant 640 --check \
    && /opt/vonk/bin/tessera-serve --recipe yolo26x-dgx-spark --variant 640 --check \
    && rm -rf /tmp/check

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models mounts: the Model
# holds exactly one .pt file, which tesserax finds in the /models/target directory the wrapper passes.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
