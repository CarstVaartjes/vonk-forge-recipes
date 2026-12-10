FROM ghcr.io/ggml-org/llama.cpp@sha256:1455c77ebc28b94478efb32370dbfa15f86d240c081f95c5b364e3145080757d

# Upstream shared libraries live beside the binary; Vonk runs from /tmp.
ENV LD_LIBRARY_PATH="/app:${LD_LIBRARY_PATH}"

LABEL org.opencontainers.image.source="https://github.com/ggml-org/llama.cpp" \
      org.opencontainers.image.revision="f7c9e791ea1695e3c3ae5912e387d707d37284d3" \
      org.opencontainers.image.version="b13151" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.upstream-image-tag="server-cuda13-b13151"

COPY --chmod=0755 llama-server /opt/vonk/bin/llama-server
COPY --chmod=0755 verify-runtime.sh /opt/vonk/verify-runtime.sh

RUN /opt/vonk/verify-runtime.sh \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
