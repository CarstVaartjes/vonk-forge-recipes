# Enntity's SparkGLM 0.4.0 (Enntity/sparkglm at commit ac53043b, AGPL-3.0-only) serves GLM-5.3-Flash on two DGX Sparks
# with Atlas, Enntity's fork of the Atlas inference engine (Enntity/atlas, branch spark, commit bb9e2b82, AGPL-3.0-only):
# one Rust binary (/usr/local/bin/spark) with its own CUDA kernels, NCCL plus its own ibverbs RDMA collectives, and an
# OpenAI-compatible server, on nvidia/cuda 13.0.0 runtime (ubuntu24.04, arm64). The creator publishes the image its
# start.sh pulls, built from the kit's install/ tree (label io.enntity.sparkglm.install-tree dfad72fd, the git tree of
# install/ at that commit): ghcr.io/enntity/atlas-sparkglm:0.4.0, the linux/arm64 image by digest. This recipe runs it
# as it is: nothing of the engine or the kit is vendored or rebuilt here. The image's entrypoint, the creator's
# /opt/atlas/serve.py, stays the launcher; this layer adds only the Controller placement wrapper (atlas-serve), the peer
# watchdog and the non-root user. The build runs the wrapper's check against the image's serve.py and profiles.
# Kit: https://github.com/Enntity/sparkglm/tree/ac53043b467dbdaad1c939a4b644cfdebbc0d77e
# Base: the linux/arm64 image ghcr.io/enntity/atlas-sparkglm:0.4.0, by digest.
FROM ghcr.io/enntity/atlas-sparkglm@sha256:982e17aa9ea3590e2f51c3666ec461e3e81747b139cbbf9b99f3887f2dd721dd

LABEL org.opencontainers.image.source="https://github.com/Enntity/sparkglm" \
      org.opencontainers.image.revision="ac53043b467dbdaad1c939a4b644cfdebbc0d77e" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY --chmod=0755 atlas-serve /opt/vonk/bin/atlas-serve
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
RUN test -x /usr/local/bin/spark && test -f /opt/atlas/serve.py && test -f /opt/atlas/profiles/4x1m.json \
    && python3 /opt/vonk/bin/atlas-serve --check \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# start-node.sh's container environment that the profile does not set.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_CACHE_MAXSIZE=4294967296
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
