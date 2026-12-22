FROM docker.io/vllm/vllm-openai@sha256:fd33bec1578f312a01547cc6b9691a5154c3e8bcfb76d2b35acb657bfc4eee8f
# Tencent documents `vllm serve` for this model and no container. This vLLM nightly has the HYV3ForCausalLM model class.
LABEL org.opencontainers.image.source="https://huggingface.co/tencent/Hy-MT3-30B-A3B/tree/e49cfa2853de9219845c81d3e96cb1010cacf133" \
      org.opencontainers.image.revision="e49cfa2853de9219845c81d3e96cb1010cacf133"
RUN install --directory --mode=0755 /opt/vonk/bin \
    && install --directory --mode=0770 --owner=10001 --group=10001 /outputs /outputs/cache
COPY --chmod=0755 launcher /opt/vonk/bin/vllm
COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    HF_HOME=/outputs/cache/huggingface \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1
WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
