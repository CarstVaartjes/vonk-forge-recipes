FROM docker.io/eugr/spark-vllm-b12x@sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215

# neko-legends/spark-bench (be885be2002f66767bd9a996070bbe36a3d3f863) lane "GLM-5.3-Flash FP4 · vLLM" on four DGX Sparks, TP-4.
# https://github.com/neko-legends/spark-bench/blob/be885be2002f66767bd9a996070bbe36a3d3f863/results/glm53-fp4-vllm-20261017/serve/launch-glm53-fp4-tp4.sh
# The launcher's IMAGE (glm53-fp4-vllm:b12x-20261015) is a local tag of eugr/spark-vllm-b12x at the digest its results README names
# (sha256:03a95654...3595, built 2026-10-15), pinned here by that digest. Added: the creator's thinking-switch chat template at the
# path the launcher mounts it, the licence, the Vonk launcher and peer watchdog, and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/neko-legends/spark-bench" \
      org.opencontainers.image.revision="be885be2002f66767bd9a996070bbe36a3d3f863"
COPY LICENSE /opt/vonk/LICENSE.upstream
COPY results/glm53-fp4-vllm-20261017/serve/chat_template.thinkswitch.jinja /glm53cfg/chat_template.thinkswitch.jinja
COPY --chmod=0755 vllm-wrapper /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
RUN python3 -c "import vllm" \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
