# The creator's Ergo-1.1T kit for four DGX Sparks (MiaAI-Lab/Ergo-1.1T-DGX-Sparks, Apache-2.0): TensorFold's native Zig/CUDA server,
# upstream commit bf1a2eb2 (the kit's TF_REF) plus the kit's 38 engine patches (patches/engine, the native Ergo CUDA engine) and its 17
# mul1 patches (patches/engine-mul1, applied on top as the kit does by default), built for sm_121 (GB10) on CUDA 13.3.1. The kit's one
# tier is four ranks (TP=4), serving the creator's EXL3 v2 2.5 bpw mul1 checkpoint with the Ergo-dspark drafter.
# The creator publishes no image (scripts/config.sh: IMAGE is empty, start.sh builds tensorfold-ergo-spark:<hash> locally), so this is
# the kit's own docker/Dockerfile, stage for stage (ERGO_MCG=0, SM=121, ZIG 0.17.0, xgrammar v0.2.8), with the Controller's static
# source policy applied: digest-pinned bases, literal https hosts, no BuildKit cache mount, the engine fetched as its codeload archive
# and checked by SHA-256 (the kit fetches the commit with git), and the `fatbins` step added for the build-time kernel scan.
# ZIG_CPU=baseline, not the kit's `native`: the kit builds on the Spark that runs it, this image is built on a hosted arm64 runner and
# must run on a GB10. Thin layer on top: the Controller placement wrapper, the licence texts and the non-root user.
FROM nvcr.io/nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:afc92f9727f96346f2912934f11e5a43aa0581aca4a826bd5c8fd4ab6b152bcc AS build
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils cmake libibverbs-dev python3 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && ln -s /opt/zig/zig /usr/local/bin/zig \
 && test "$(zig version)" = 0.17.0

# xgrammar v0.2.8, checked by commit and tag as the kit does.
RUN git clone -q --depth 1 --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar.git /src/xgrammar \
 && test "$(git -C /src/xgrammar rev-parse HEAD)" = 97787376faee5ed8466cfad57c99855e4ce2f6aa \
 && test "$(git -C /src/xgrammar describe --tags --exact-match)" = v0.2.8

# Engine: TensorFold bf1a2eb2 (the kit's TF_REF, by its codeload archive), then patches/engine/*.patch and patches/engine-mul1/*.patch
# applied in filename order, as the kit's Dockerfile does with ERGO_MCG=0.
WORKDIR /src/tensorfold
RUN curl -fsSL --retry 3 -o /tmp/tensorfold.tar.gz https://codeload.github.com/ashhart/TensorFold/tar.gz/bf1a2eb229fca83bda61125122b22c4edd5a5033 \
 && echo "d8effbdf4ad8ac5155614a7973feb2f5bec8c0ef84c662edf085a65ed22ea7c6  /tmp/tensorfold.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/tensorfold.tar.gz --strip-components=1 -C /src/tensorfold \
 && rm /tmp/tensorfold.tar.gz
COPY patches/engine/ /opt/tf-patches/engine/
COPY patches/engine-mul1/ /opt/tf-patches/engine-mul1/
RUN n=0; for p in /opt/tf-patches/engine/*.patch /opt/tf-patches/engine-mul1/*.patch; do \
      echo "apply ${p#/opt/tf-patches/}"; git apply --check "${p}" && git apply "${p}" || exit 1; n=$((n + 1)); \
    done \
 && echo "${n} engine patch(es) applied"
RUN test "$(cat .zig-version)" = 0.17.0 \
 && zig build native grammar fatbins --prefix /opt/tensorfold --summary failures \
      -Doptimize=fast -Dcpu=baseline -Dstrip=false \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dtp-nvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dxgrammar=/src/xgrammar \
 && /opt/tensorfold/native/bin/tensorfold-native --version
# Build-time sm_121 kernel scan (scan-sm121.py, docs/recipe-authoring.md): the creator's image is not published, so every kernel image the
# engine embeds (the `fatbins` install of this same build) and the server must carry code a GB10 can load. The fatbin directory is
# removed afterwards: the engine embeds those images. Not covered: a runtime JIT of kernels the binaries do not embed.
COPY scan-sm121.py /opt/scan-sm121.py
RUN ls /opt/tensorfold/fatbin/*.fatbin >/dev/null \
 && python3 /opt/scan-sm121.py $(for f in /opt/tensorfold/fatbin/*.fatbin; do echo --require $f; done) \
      /opt/tensorfold/native/bin/tensorfold-native \
 && rm -rf /opt/tensorfold/fatbin
RUN mkdir -p /opt/tensorfold/LICENSES/tensorfold \
 && cp -r LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES /opt/tensorfold/LICENSES/tensorfold/ \
 && cp /src/xgrammar/LICENSE /opt/tensorfold/LICENSES/xgrammar-Apache-2.0.txt \
 && cp /src/xgrammar/NOTICE /opt/tensorfold/LICENSES/xgrammar-NOTICE.txt

# The CUDA runtime image carries libcublasLt, libnccl.so.2 (the engine needs 2.30.0 or newer) and, with rdma-core below, the
# libibverbs and mlx5 provider the engine's RoCE transport dlopens. libcuda.so.1 comes from the host driver.
FROM nvcr.io/nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:585155539dd4ff2ab653ee59d812aae81a9406a5804596d516c06e3a5719eb26
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
LABEL org.opencontainers.image.source="https://github.com/MiaAI-Lab/Ergo-1.1T-DGX-Sparks" \
      org.opencontainers.image.revision="c488d867deb47c01fdb0838fcd524f1bf22a7b32" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1" \
      tf.engine="zig" \
      tf.model="ergo" \
      tf.ref="bf1a2eb229fca83bda61125122b22c4edd5a5033" \
      tf.sm="121" \
      tf.zig="0.17.0"
RUN apt-get update \
 && apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers rdma-core \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold/ /opt/tensorfold/
RUN so=$(find /usr/lib /lib -name 'libnccl.so.2*' | head -1) \
 && test -n "${so}" \
 && ver=$( { grep -aoE '[0-9]+\.[0-9]+\.[0-9]+' "${so}" || true; } | { grep -xE '2\.[0-9]+\.[0-9]+' || true; } \
           | sort -u -t. -k1,1n -k2,2n -k3,3n | tail -1 ) \
 && echo "libnccl: ${so} (${ver:-unknown}), engine minimum 2.30.0" \
 && if [ -n "${ver}" ]; then \
      printf '%s\n%s\n' 2.30.0 "${ver}" | sort -C -t. -k1,1n -k2,2n -k3,3n \
        || { echo "libnccl ${ver} is older than 2.30.0" >&2; exit 1; }; \
    fi \
 && ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native \
 && tensorfold-native --version \
 && ! ldd /opt/tensorfold/native/bin/tensorfold-native | grep "not found" | grep -v -e libcuda.so -e libnvidia \
 && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY licenses /opt/vonk/licenses
COPY chat_template.jinja /opt/vonk/templates/ergo.jinja
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
ENV HF_HUB_OFFLINE=1 HOME=/outputs/cache/home XDG_CACHE_HOME=/outputs/cache TMPDIR=/outputs/cache/tmp CUDA_CACHE_PATH=/outputs/cache/cuda
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
