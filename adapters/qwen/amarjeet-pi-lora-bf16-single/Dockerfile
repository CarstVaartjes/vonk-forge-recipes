FROM vllm/vllm-openai@sha256:3016f449f5bf9bbe171406b7715822acb49026a4a404ba830f482575c02302d6
# amarjeet's Qwen3.8-27B-pi-LoRA-vLLM tier runs the vLLM v0.26.0-aarch64-ubuntu2404 image by the index digest in
# recipes/Qwen3.8-27B-pi-LoRA-vLLM/profiles.sh; we pin its linux/arm64 manifest and add the launcher.
LABEL org.opencontainers.image.source="https://github.com/amarjeet/dgx-spark-recipes" \
      org.opencontainers.image.revision="92e96d1c2c99ef403017f0e8517d352913e87675"
RUN install --directory --mode=0755 /opt/vonk/bin /inputs \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
COPY --chmod=0755 launcher /opt/vonk/bin/vllm
ENV HOME=/state HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
