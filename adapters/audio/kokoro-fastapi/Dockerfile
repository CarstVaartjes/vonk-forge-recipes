FROM ghcr.io/remsky/kokoro-fastapi-gpu@sha256:a8dcf9d6449f7f9b2055d95615834bbef89bba8ec472f9caf1ec4f965dc7ed6d

# The creator's image ends as appuser; the thin layer below installs as root.
USER root

LABEL org.opencontainers.image.source="https://github.com/remsky/Kokoro-FastAPI" \
      org.opencontainers.image.revision="1df389b7db4c5371d8d665dc2e6409c08e731b6f" \
      org.opencontainers.image.version="v0.10.0" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.upstream-image="ghcr.io/remsky/kokoro-fastapi-gpu:v0.10.0 (linux/arm64, CUDA 12.9)"

# The creator's image runs `uvicorn api.src.main:app` from /app; the launcher starts the
# same app on the platform's host and port, with the weights read from the /models mount.
COPY --chmod=0755 kokoro-serve.py /opt/vonk/bin/pytorch-server
RUN /app/.venv/bin/python -m py_compile /opt/vonk/bin/pytorch-server

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
# The run-time user must read the creator's /app tree and its Python environment.
RUN /app/.venv/bin/python -c "import fastapi, uvicorn" \
    && ! find /app /opt/uv-python ! -perm -o+r -print | grep .
ENTRYPOINT []
CMD []
