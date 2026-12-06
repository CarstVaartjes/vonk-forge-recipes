FROM vllm/vllm-openai@sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648

# amarjeet's Inkling-2-Mini-NVFP4-vLLM tier (a port of tonyd2wild's kit) runs vLLM's published Inkling 2 Mini image
# (vllm/vllm-openai:inkling-2-mini, by the index digest in recipes/Inkling-2-Mini-NVFP4-vLLM/profiles.sh); we pin its
# linux/arm64 manifest and only add the Vonk launcher and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/amarjeet/dgx-spark-recipes" \
      org.opencontainers.image.revision="92e96d1c2c99ef403017f0e8517d352913e87675" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

COPY --chmod=0755 vllm /opt/vonk/bin/vllm
COPY verify-runtime.py /opt/vonk/verify-runtime.py

RUN python3 /opt/vonk/verify-runtime.py \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
