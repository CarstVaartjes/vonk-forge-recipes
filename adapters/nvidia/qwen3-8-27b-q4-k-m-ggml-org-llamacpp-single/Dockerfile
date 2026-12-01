FROM ghcr.io/ggml-org/llama.cpp@sha256:fd949453fd73b4697bf617649c2b24769da46ba997af983bdbd84dc346f35b4e

# Upstream shared libraries live beside the binary; Vonk runs from /tmp.
ENV LD_LIBRARY_PATH="/app:${LD_LIBRARY_PATH}"

LABEL org.opencontainers.image.source="https://github.com/ggml-org/llama.cpp" \
      org.opencontainers.image.revision="171527522610996f5f0acf12334e185156ca8f44" \
      org.opencontainers.image.version="1.1.0" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.upstream-image-tag="server-cuda13-v1.1.0"

COPY --chmod=0755 llama-server /opt/vonk/bin/llama-server
COPY --chmod=0755 verify-runtime.sh /opt/vonk/verify-runtime.sh

RUN /opt/vonk/verify-runtime.sh \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
