# Enntity's SparkChonk 0.8.1 (Enntity/sparkchonk at commit b02b1c19, AGPL-3.0-only) serves Mistral 5 Nano Preview
# (NemoChonk 95B-A7B) text and vision on one Spark with Atlas, Enntity's fork of the Atlas inference engine (Enntity/atlas,
# AGPL-3.0-only): the native nemochonk runner (Rust with its own CUDA kernels, built into it as sm_121a code) behind
# the creator's Python front end (Mistral Common tokenizer, image tiling, the OpenAI-compatible loopback API).
# The creator publishes no image: its start.sh builds the runner on the host and runs the front end from a venv (its
# install/Dockerfile packages only the native pipe). So this builds the same pieces from the kit's pins:
#   - the runner: the Atlas commit (and git tree) of the kit's install/atlas-source.json, fetched as its codeload archive
#     and checked by sha256 (the archive is over the package's source-file limit, so it is not vendored), built as
#     start.sh's build_engine does: Rust 1.93.1 (the workspace's rust-toolchain.toml), `cargo build --locked --release
#     -p spark-runtime --example nemochonk` with ATLAS_TARGET_HW=gb10, ATLAS_TARGET_MODEL=nemochonk-nano,
#     ATLAS_TARGET_QUANT=mxfp4, CUDARC_CUDA_VERSION=13000 and CARGO_BUILD_JOBS=4, on CUDA 13.4 (the creator's toolkit);
#   - the runtime: the kit's install/Dockerfile base (nvidia/cuda 13.4.1 runtime, ubuntu24.04, arm64, by digest) with the
#     runner, Python 3.12 and the creator's install/requirements.txt pins in a venv, the rest of the closure locked in
#     requirements.lock at the kit commit's time (uv --exclude-newer), installed with --require-hashes;
#   - the creator's front end (install/*.py) byte for byte, the licence texts, the Controller wrapper (atlas-serve) and
#     the non-root user. The build runs the wrapper's check against the front end and the ldd check on the runner.
# Kit: https://github.com/Enntity/sparkchonk/tree/b02b1c1996332ad7747dcd572c83961927ebd31d
ARG ATLAS_COMMIT=9188b2ab72d524ddd45ff5c9d8cac060833265e6
ARG ATLAS_ARCHIVE_SHA256=2ae353adcda35c2561c40868955765220f2b6dc99871a3ce90d122a2b08bdda8
ARG RUSTUP_INIT_SHA256=62688ed6e38d7331725d3d7d6029811188350be85d74f07f6edf22929a8a9125

FROM docker.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37 AS engine
ARG ATLAS_COMMIT
ARG ATLAS_ARCHIVE_SHA256
ARG RUSTUP_INIT_SHA256
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8 PATH="/root/.cargo/bin:${PATH}"
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates curl pkg-config python3 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://static.rust-lang.org/rustup/archive/1.29.4/aarch64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init \
    && echo "${RUSTUP_INIT_SHA256}  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y --profile minimal --default-toolchain 1.93.1 \
    && rm /tmp/rustup-init \
    && test "$(rustc --version | cut -d' ' -f2)" = 1.93.1
WORKDIR /opt/atlas
RUN curl -fsSL --retry 3 -o /tmp/atlas.tar.gz "https://codeload.github.com/Enntity/atlas/tar.gz/${ATLAS_COMMIT}" \
    && echo "${ATLAS_ARCHIVE_SHA256}  /tmp/atlas.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/atlas.tar.gz --strip-components=1 \
    && rm /tmp/atlas.tar.gz
# start.sh's build environment (its build_engine step).
ENV ATLAS_TARGET_HW=gb10 ATLAS_TARGET_MODEL=nemochonk-nano ATLAS_TARGET_QUANT=mxfp4 CUDARC_CUDA_VERSION=13000 \
    CARGO_BUILD_JOBS=4 CUDA_HOME=/usr/local/cuda LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN cargo build --locked --release -p spark-runtime --example nemochonk \
    && install -D -m 0755 target/release/examples/nemochonk /opt/sparkchonk/bin/nemochonk \
    && install -D -m 0644 LICENSE /opt/sparkchonk/licenses/atlas/LICENSE
# atlas-kernels compiles each kernel to one fatbin and embeds exactly these files (include_bytes!). No fatbin at all
# leaves the pattern itself as the file name, which fails too.
COPY scan-sm121.py /tmp/scan-sm121.py
RUN python3 /tmp/scan-sm121.py $(for f in target/release/build/atlas-kernels-*/out/*.fatbin; do echo --require "$f"; done)

FROM docker.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962
ARG ATLAS_COMMIT

LABEL org.opencontainers.image.source="https://github.com/Enntity/sparkchonk" \
      org.opencontainers.image.revision="b02b1c1996332ad7747dcd572c83961927ebd31d" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      io.vonk.atlas.source="https://github.com/Enntity/atlas" \
      io.vonk.atlas.revision="${ATLAS_COMMIT}" \
      ai.vonkforge.runtime-interface="v1"

ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates python3.12 python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

# The front end's packages: the creator's install/requirements.txt, hash-locked.
COPY requirements.lock /opt/sparkchonk/requirements.lock
RUN python3.12 -m venv /opt/sparkchonk/venv \
    && /opt/sparkchonk/venv/bin/python -m pip install --no-cache-dir --require-hashes --no-deps -r /opt/sparkchonk/requirements.lock

COPY --from=engine /opt/sparkchonk/bin/nemochonk /opt/sparkchonk/bin/nemochonk
COPY --from=engine /opt/sparkchonk/licenses/atlas/LICENSE /opt/vonk/licenses/atlas/LICENSE
RUN ! ldd /opt/sparkchonk/bin/nemochonk | grep "not found" | grep -v -e libcuda.so -e libnvidia

COPY install/ /opt/sparkchonk/install/
COPY LICENSE NOTICE /opt/vonk/licenses/sparkchonk/
COPY --chmod=0755 atlas-serve /opt/vonk/bin/atlas-serve

ENV PATH="/opt/sparkchonk/venv/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1
RUN cd / && python3 /opt/vonk/bin/atlas-serve --check \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
