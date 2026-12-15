# bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark (no licence declared) at
# https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark/tree/cb615a1fc7d05b9423679d586c4ddbc9d3959129: the kit's
# Basalt DP=4 tier, four independent Basalt engines (jesdga95/basalt, MIT) behind the kit's default front door, its C++
# router, with its Python router as the loopback sidecar.
#
# The creator publishes no image and no binary (README: build it), so this runs the kit's own build:
# scripts/build_basalt_cubit.sh on Basalt at the commit the script declares (BASALT_BASE_COMMIT, ed381d20; its codeload
# archive by SHA-256) with the kit's patches/basalt-gb10-dp1-opt.patch, CUDA 13.0 (the creator's hosts,
# docs/DGX_SPARK_HOST_TUNING.md), and the cubit SM121a SASS pass (scripts/setup_cubit_wrapper.sh's ptxas wrapper running
# scripts/cubit_sass_opt.py). The kit takes kacper-daftcode/cubit (MIT) from its default branch and builds it with
# cargo; it declares no commit, so the commit and archive digest are pinned here, and the build is cargo's from the
# repository's Cargo.lock (`cargo fetch --locked`, then an offline `--locked` release build). The script's environment
# knobs only point it at these paths: BASALT_DIR, CUBIT_REPO, WRAPPER_DIR, JOBS (all cores) and BUILD_TESTING=OFF (the
# kit's parity tests are not shipped). The kit's default (no --allow-stock-fallback) needs the cubit wrapper;
# cubit_sass_opt.py keeps the stock cubin on any failure and exits 0, so the build also fails when no cubin reports
# "-> OK (strict -T)". The kit and the patch come from the kit archive at the pinned commit, by SHA-256.
# The venv is Basalt's requirements.txt at that commit, hash-locked (requirements.in, requirements.lock); the kit's
# Python router (router/, standard library only) and splice_ple_q8.py run as the kit runs them. The kit's C++ router
# (router-cpp) is built with its Makefile's flags except -mcpu=native: the image is built off the Spark that runs it,
# so the binary targets generic arm64 (the router only proxies HTTP). The RDMA benchmark, the router's SSE benchmark,
# the dreaming tiers, the benchmarks and the patch's optional native HTTP bridge (serve/fast_bridge.cpp, which the
# kit's build script does not compile; Basalt's server falls back to Python without it) are not built. Bases: rust:1.99.1-bookworm and nvcr.io/nvidia/cuda 13.0.2
# devel/runtime (ubuntu24.04), each its linux/arm64 image by digest. A build-time sm_121 kernel scan follows
# (scan-sm121.py). Thin layer on top: the Vonk placement wrapper (basalt-serve, basalt-launch), the peer watchdog,
# the licence texts and the non-root user.
ARG KIT_COMMIT=cb615a1fc7d05b9423679d586c4ddbc9d3959129
ARG KIT_ARCHIVE_SHA256=9347a4756df30c0ae311c8e42fcb53f156ee9c970abeb9fffff5368e1fa19db4
ARG BASALT_COMMIT=ed381d20abdf0fc5a2edab29a1495b9e787f38e5
ARG BASALT_ARCHIVE_SHA256=921ef3b51504b636aa62bf76b89d17af1afd5300900532bc91431e16ab77b2f6
ARG CUBIT_COMMIT=888986e8c8cc316e88480f76417d6a3687335467
ARG CUBIT_ARCHIVE_SHA256=4d97df9b53c86156f6f171a6dfe422a8f113e2b39cde76fd8d810aa022ff37a7

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS sources
ARG KIT_COMMIT
ARG KIT_ARCHIVE_SHA256
ARG BASALT_COMMIT
ARG BASALT_ARCHIVE_SHA256
ARG CUBIT_COMMIT
ARG CUBIT_ARCHIVE_SHA256
RUN test "$(uname -m)" = aarch64 \
    && mkdir -p /opt/src/kit /opt/src/basalt /opt/src/cubit \
    && curl -fsSL --retry 3 -o /tmp/kit.tar.gz "https://codeload.github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark/tar.gz/${KIT_COMMIT}" \
    && echo "${KIT_ARCHIVE_SHA256}  /tmp/kit.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/kit.tar.gz -C /opt/src/kit --strip-components=1 \
    && curl -fsSL --retry 3 -o /tmp/basalt.tar.gz "https://codeload.github.com/jesdga95/basalt/tar.gz/${BASALT_COMMIT}" \
    && echo "${BASALT_ARCHIVE_SHA256}  /tmp/basalt.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/basalt.tar.gz -C /opt/src/basalt --strip-components=1 \
    && curl -fsSL --retry 3 -o /tmp/cubit.tar.gz "https://codeload.github.com/kacper-daftcode/cubit/tar.gz/${CUBIT_COMMIT}" \
    && echo "${CUBIT_ARCHIVE_SHA256}  /tmp/cubit.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/cubit.tar.gz -C /opt/src/cubit --strip-components=1 \
    && rm /tmp/kit.tar.gz /tmp/basalt.tar.gz /tmp/cubit.tar.gz \
    && grep -qxF "BASALT_BASE_COMMIT=\"\${BASALT_BASE_COMMIT:-${BASALT_COMMIT}}\"" /opt/src/kit/scripts/build_basalt_cubit.sh \
    && test -f /opt/src/kit/patches/basalt-gb10-dp1-opt.patch \
    && test -f /opt/src/kit/router-cpp/Makefile \
    && test -f /opt/src/cubit/Cargo.lock \
    && test -f /opt/src/cubit/tables/sm121a.json.gz

FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS cubit
COPY --from=sources /opt/src/cubit /opt/src/cubit
WORKDIR /opt/src/cubit
RUN test "$(rustc --version | cut -d' ' -f2)" = 1.99.1 \
    && cargo fetch --locked \
    && cargo build --release --locked --offline --bin cubit \
    && test -x target/release/cubit
# The licence and notice files of every crate the lock fetched (cubit links them statically).
RUN mkdir -p /opt/crate-licenses \
    && for crate in "$CARGO_HOME"/registry/src/*/*/; do \
         name=$(basename "$crate"); \
         for f in "$crate"LICENSE* "$crate"COPYING* "$crate"NOTICE* "$crate"COPYRIGHT*; do \
           if [ -f "$f" ]; then mkdir -p "/opt/crate-licenses/$name" && cp "$f" "/opt/crate-licenses/$name/" || exit 1; fi; \
         done; \
       done \
    && test -n "$(ls /opt/crate-licenses)"

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS engine
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# cmake 3.28 (Basalt's CMakeLists.txt needs 3.24), git (the kit script applies the patch with `git apply`), python3 (the
# ptxas wrapper runs cubit_sass_opt.py; the venv), g++ and make (the C++ router's Makefile).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates cmake g++ git make python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
COPY --from=sources /opt/src/kit /opt/src/kit
COPY --from=sources /opt/src/basalt /opt/basalt
COPY --from=sources /opt/src/cubit /opt/src/cubit
COPY --from=cubit /opt/src/cubit/target/release/cubit /opt/src/cubit/target/release/cubit
WORKDIR /opt/basalt
# One tree, /opt/basalt, in both stages: the binaries ship to its bin/, and `basalt serve` runs the server and venv of
# the directory above its binary.
RUN BASALT_DIR=/opt/basalt CUBIT_REPO=/opt/src/cubit WRAPPER_DIR=/opt/cuda-cubit BUILD_TESTING=OFF JOBS="$(nproc)" \
      bash /opt/src/kit/scripts/build_basalt_cubit.sh 2>&1 | tee /tmp/basalt-build.log \
    && optimized=$(grep -c -- "-> OK (strict -T)" /tmp/basalt-build.log || true) \
    && echo "cubit strict -T rewrites: ${optimized}" \
    && test "${optimized}" -gt 0 \
    && test -x bin/basalt.spark_dp1_opt \
    && test -x bin/basalt-vision \
    && rm /tmp/basalt-build.log
# The kit's C++ router: its own Makefile, with only -mcpu=native removed (the build fails if the flag is gone, so a
# creator flag change is seen), the router target only.
RUN cd /opt/src/kit/router-cpp \
    && grep -q -- ' -mcpu=native' Makefile \
    && sed -i 's/ -mcpu=native//' Makefile \
    && make -C /opt/src/kit/router-cpp qwen4_router_cpp \
    && /opt/src/kit/router-cpp/qwen4_router_cpp --help
COPY requirements.lock /opt/vonk-build/requirements.lock
RUN python3 -m venv /opt/basalt/.venv \
    && /opt/basalt/.venv/bin/pip install --no-deps --require-hashes --no-cache-dir -r /opt/vonk-build/requirements.lock \
    && /opt/basalt/.venv/bin/python -c "import jinja2, numpy, PIL, psutil, pypdf, regex, tqdm, yaml"
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): the engine and the vision sidecar it
# starts must carry device code a GB10 loads.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require bin/basalt.spark_dp1_opt bin/basalt-vision

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG KIT_COMMIT
ARG KIT_ARCHIVE_SHA256
ARG BASALT_COMMIT
ARG CUBIT_COMMIT
LABEL org.opencontainers.image.source="https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark" \
      org.opencontainers.image.revision="${KIT_COMMIT}" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.source-archive-sha256="${KIT_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1" \
      basalt.ref="${BASALT_COMMIT}" \
      cubit.ref="${CUBIT_COMMIT}"
# python3: the venv's interpreter, the kit's Python router and the peer watchdog; curl: the launcher's health reads; procps: pgrep for
# the kit's split_pe CPU pinning (taskset is util-linux).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates curl procps python3 \
    && rm -rf /var/lib/apt/lists/* \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --from=engine /opt/basalt/.venv /opt/basalt/.venv
COPY --from=engine --chmod=0755 /opt/basalt/bin/basalt.spark_dp1_opt /opt/basalt/bin/basalt-vision /opt/basalt/bin/
COPY --from=engine /opt/basalt/serve /opt/basalt/serve
COPY --from=engine /opt/basalt/tools /opt/basalt/tools
COPY --from=engine /opt/basalt/data /opt/basalt/data
COPY --from=engine /opt/basalt/LICENSE /opt/basalt/THIRD_PARTY_LICENSES /opt/basalt/
COPY --from=sources /opt/src/kit/router /opt/kit/router
COPY --from=engine --chmod=0755 /opt/src/kit/router-cpp/qwen4_router_cpp /opt/kit/router-cpp/qwen4_router_cpp
COPY --from=sources /opt/src/kit/scripts/splice_ple_q8.py /opt/kit/scripts/splice_ple_q8.py
COPY --from=sources /opt/src/cubit/LICENSE /opt/basalt/licenses/cubit/LICENSE
COPY --from=cubit /opt/crate-licenses /opt/basalt/licenses/cubit-crates
# libcuda comes from the host driver at run time; the base carries cudart and cuBLAS.
RUN ! ldd /opt/basalt/bin/basalt.spark_dp1_opt /opt/basalt/bin/basalt-vision /opt/kit/router-cpp/qwen4_router_cpp \
    | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 basalt-serve /opt/vonk/bin/basalt-serve
COPY --chmod=0755 basalt-launch /opt/vonk/bin/basalt-launch
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

ENV PATH=/opt/basalt/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
