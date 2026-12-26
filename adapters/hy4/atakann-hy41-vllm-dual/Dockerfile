FROM vllm/vllm-openai@sha256:bb5faa640fc35eaa108c1bf49c93d78a22e5274ff71e926c8e10bf93a9fac0a1

# atakann's hy4.1-flash-nvfp4-vllm-tp2 tier runs vLLM's public Hy4.1 flash image the kit's yaml names by index digest
# (vllm/vllm-openai@sha256:fce36dbf...); we pin its linux/arm64 manifest (kit-lock.json). The kit patches nothing for this tier.
# We add the two-Spark launcher (Controller rendezvous and the peer watchdog), the writable cache paths, the shared media download step
# and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="174793aca152243e8dbf963ec9ba920916e147eb" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner=10001 --group=10001 /state /outputs /outputs/cache /outputs/cache/flashinfer /outputs/cache/triton

ENV HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    VLLM_CACHE_ROOT=/outputs/cache \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer \
    TRITON_CACHE_DIR=/outputs/cache/triton

WORKDIR /state
USER 10001:10001
ENTRYPOINT []
