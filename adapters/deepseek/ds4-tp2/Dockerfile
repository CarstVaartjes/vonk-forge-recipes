FROM nvcr.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37 AS build

# libibverbs-dev: ds4_tp.c includes <infiniband/verbs.h> only when it is present (the creator's RDMA transport).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/src
# Upstream commit archive with gguf-tools/imatrix, gguf-tools/quality-testing/data and speed-bench removed (unused by make cuda-spark; keeps the bundle small).
COPY vendor/ds4-9004a48bf9a0a1ef18ebb60b0ac5bd709d89341e.tar.gz /tmp/ds4.tar.gz
RUN test "$(uname -m)" = aarch64 \
    && echo "78fdd4db5f47e7e91b9e4d3c9ca959b76bac52baf8524fb48b997efc44fb2832  /tmp/ds4.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/ds4.tar.gz \
    && mv "ds4-9004a48bf9a0a1ef18ebb60b0ac5bd709d89341e" ds4 \
    && make -C ds4 cuda-spark \
    && test -x ds4/ds4-server \
    && test -x ds4/ds4

FROM nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962

LABEL org.opencontainers.image.source="https://github.com/antirez/ds4" \
      org.opencontainers.image.revision="9004a48bf9a0a1ef18ebb60b0ac5bd709d89341e" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="78fdd4db5f47e7e91b9e4d3c9ca959b76bac52baf8524fb48b997efc44fb2832"

# ds4 loads libibverbs.so.1 at run time (dlopen); ibverbs-providers carries the ConnectX-7 (mlx5) provider.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes libibverbs1 ibverbs-providers \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 vonk \
    && useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home \
        --shell /usr/sbin/nologin vonk \
    && install --directory --owner 10001 --group 10001 /opt/vonk/bin /state
# ds4-server is the coordinator (serves HTTP); the ds4 CLI is the only binary that runs --role worker.
COPY --from=build --chmod=0755 /opt/src/ds4/ds4-server /opt/vonk/bin/ds4-server
COPY --from=build --chmod=0755 /opt/src/ds4/ds4 /opt/vonk/bin/ds4
COPY --from=build /opt/src/ds4/LICENSE /opt/vonk/LICENSE.ds4
# A shared library the runtime base lacks fails the image build, not the hardware start.
# libcuda and libnvidia-* are injected by the host driver at run time, so they are not found here.
RUN ! ldd /opt/vonk/bin/ds4-server /opt/vonk/bin/ds4 | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 ds4-serve /opt/vonk/bin/ds4-serve

ENV HOME=/state \
    HF_HUB_OFFLINE=1
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
