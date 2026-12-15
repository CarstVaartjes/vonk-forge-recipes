FROM docker.io/vllm/vllm-openai@sha256:8e173ec0c0918def2fd7d651d5ab4cf5c19ed1c3c560acf3b9e23205963a6fb0
LABEL org.opencontainers.image.source="https://github.com/vllm-project/vllm" \
      org.opencontainers.image.revision="910d7541d864bc0c637d19e4561fb54c2a25393b" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.upstream-image="vllm/vllm-openai:nemotron-3.5-decision-8b (arm64), named by the Nemotron 3.5 Decision 8B model cards"
RUN install --directory --mode=0755 /opt/vonk/bin /inputs \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
COPY --chmod=0755 launcher /opt/vonk/bin/vllm
COPY --chmod=0444 smoke.py /opt/vonk/decision-smoke.py
RUN python3 /opt/vonk/decision-smoke.py
ENV HOME=/state HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
