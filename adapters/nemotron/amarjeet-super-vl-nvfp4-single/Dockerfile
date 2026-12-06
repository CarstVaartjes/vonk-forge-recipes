FROM vllm/vllm-openai@sha256:fd33bec1578f312a01547cc6b9691a5154c3e8bcfb76d2b35acb657bfc4eee8f
# amarjeet's Nemotron-3.5-Super-VL-NVFP4-vLLM tier runs the vLLM nightly-3f1bcfd8 image the model card names (IMAGE= in
# recipes/Nemotron-3.5-Super-VL-NVFP4-vLLM/profiles.sh, by index digest); we pin its linux/arm64 manifest and add the launcher.
LABEL org.opencontainers.image.source="https://github.com/amarjeet/dgx-spark-recipes" \
      org.opencontainers.image.revision="92e96d1c2c99ef403017f0e8517d352913e87675"
RUN install --directory --mode=0755 /opt/vonk/bin /inputs \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
COPY --chmod=0755 launcher /opt/vonk/bin/vllm
ENV HOME=/state HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
