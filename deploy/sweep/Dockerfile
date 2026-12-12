# The vonk-sweep toolchain (AGENTS.md "Hardware sweep: operation"): no sweep code and no secrets.
# bootstrap.sh clones the recipes source at run time and reads every secret from a file;
# Python packages, vonkctl and its Python come from the source and its installer into
# the /cache volume, so only an OS toolchain change needs a new image.

# The one uv version is owned by .github/actions/setup-tooling/action.yml;
# sweep-image.yml passes it in.
ARG UV_VERSION
FROM ghcr.io/astral-sh/uv:${UV_VERSION} AS uv

FROM python:3.14-slim-trixie@sha256:03d49e06b761277805c529646a538515c22d7b1e2240fc62b704b0e027a2ae2e

# ffmpeg supplies ffprobe for the video-metadata job assertions; openssl and curl are
# the vonkctl installer's own requirements.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl ffmpeg gh git openssl tini \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /usr/local/bin/
COPY --chmod=0755 bootstrap.sh /usr/local/bin/vonk-sweep-bootstrap

ENV UV_CACHE_DIR=/cache/uv \
    UV_PYTHON_INSTALL_DIR=/cache/python \
    UV_TOOL_DIR=/cache/tools \
    UV_TOOL_BIN_DIR=/cache/bin \
    PATH=/cache/bin:$PATH \
    XDG_CONFIG_HOME=/state/secrets \
    GIT_TERMINAL_PROMPT=0

# tini without -g: SIGTERM reaches bootstrap.sh alone, which forwards it to `uv run`,
# which forwards it to the sweep. With -g the sweep would get it twice.
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/usr/local/bin/vonk-sweep-bootstrap"]
