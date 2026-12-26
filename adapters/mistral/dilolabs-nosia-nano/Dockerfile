# dilolabs/nosia-nano 10.2.0 (Apache-2.0): a Rust and CUDA inference engine for Mistral's NemoChonk Nano 95B-A7B Preview on
# one DGX Spark (GB10, sm_121a only), serving the OpenAI-compatible API itself. This is the image the creator's Compose file
# runs by default: 10.1.0 in the 512K profile (four sessions, 524,288 positions each), which 10.2.0 keeps because its engine
# source is unchanged; it has the engine, cuBLAS, the licence texts, NANO_MODE=fp4 and CUDA_CACHE_DISABLE=1. Added are socat
# and the Controller launcher (nosia-serve). The creator's NANO_BIND and NANO_API_KEY_FILE defaults are not used: the
# launcher binds the engine to loopback with no key and puts socat on the platform's address.
# Source: https://github.com/dilolabs/nosia-nano/tree/bb4ad4bc34c4d52621ec86612405d51d11d8aeb2
FROM ghcr.io/dilolabs/nosia-nano@sha256:92050635eae6b425e92a14de8f7824885d4cc1061ad3a2de2ea55fe25ecf8244
LABEL org.opencontainers.image.source="https://github.com/dilolabs/nosia-nano" \
      org.opencontainers.image.revision="bb4ad4bc34c4d52621ec86612405d51d11d8aeb2" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
USER 0
# socat forwards the platform's address to the engine's loopback listener (nosia-serve).
RUN apt-get update \
    && apt-get install -y --no-install-recommends socat \
    && rm -rf /var/lib/apt/lists/*
COPY --chmod=0755 nosia-serve /opt/vonk/bin/nosia-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
WORKDIR /opt/vonk
USER 10001:10001
HEALTHCHECK NONE
ENTRYPOINT []
