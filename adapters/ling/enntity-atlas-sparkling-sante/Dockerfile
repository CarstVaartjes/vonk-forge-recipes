# Enntity's SparkLing 0.1.5 (Enntity/sparkling at commit 4523f245, AGPL-3.0-only) serves Ling 3.2 Air and LingSante 3.1
# Air VL on one DGX Spark with Atlas, Enntity's fork of the Atlas inference engine (Enntity/atlas, branch ling/3.2-air,
# commit f9d0ebf9, AGPL-3.0-only): one Rust binary (/usr/local/bin/spark) with its own CUDA kernels and an
# OpenAI-compatible server, on nvidia/cuda 13.0.0 runtime (ubuntu24.04, arm64). The creator publishes the image its
# start.sh pulls, tagged with the git tree of the kit's install/ (cacf8ea89389, the tree at that commit, the same image as
# tag 0.1.5): the linux/arm64 image by digest. This recipe runs it as it is: nothing of the engine is vendored or rebuilt
# here. The image's launcher, the creator's /opt/atlas/serve.py, stays the launcher; this layer adds the platform wrapper
# (atlas-serve), the kit's install/prepare_sante_draft.py, which start.sh runs on the host and the image does not carry,
# and the non-root user. The build runs the wrapper's check for LingSante against the image's serve.py and
# profile as that user. Ling has its own context, enntity-atlas-sparkling.
# Kit: https://github.com/Enntity/sparkling/tree/4523f245747abc058a5f80828f92ac6834b849c6
# Base: the linux/arm64 image ghcr.io/enntity/atlas-sparkling:cacf8ea89389 (0.1.5), by digest.
FROM ghcr.io/enntity/atlas-sparkling@sha256:00368684bdef1400599164f240e0e3314779ab611b437b8ed39b6dd706f298eb

LABEL org.opencontainers.image.source="https://github.com/Enntity/sparkling" \
      org.opencontainers.image.revision="4523f245747abc058a5f80828f92ac6834b849c6" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY --chmod=0755 atlas-serve /opt/vonk/bin/atlas-serve
COPY --chmod=0644 install/prepare_sante_draft.py /opt/vonk/sparkling/prepare_sante_draft.py
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
RUN test -x /usr/local/bin/spark && command -v ffmpeg >/dev/null \
    && PYTHONDONTWRITEBYTECODE=1 python3 /opt/vonk/bin/atlas-serve --check sante-air-vl
ENTRYPOINT []
