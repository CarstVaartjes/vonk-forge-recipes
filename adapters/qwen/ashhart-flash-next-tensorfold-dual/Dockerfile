# ashhart's Qwen3.8-Flash-Next-2x-DGX-Sparks kit (Apache-2.0): TensorFold native server at the revision scripts/build.sh
# pins, with patches/tensorfold.patch applied and verified against its expected Git tree, compiled with Zig 0.17.0 for
# GB10 (-Dgpu=spark -Dcpu=cortex_a725). The creator publishes no image: scripts/build.sh compiles on the head Spark and
# runs the binary directly. This file reproduces that build from kit-lock.json so the 471 KiB upstream patch is fetched
# at its pinned commit rather than committed here.
# On top: the shared multi-Spark TensorFold launcher (c75de00c-tensorfold-serve), tensorfold-loopback with socat (the
# engine serves an unkeyed listener only on loopback or a Unix socket), NCCL 2.30.7, and the non-root user.
FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils python3 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && ln -s /opt/zig/zig /usr/local/bin/zig \
 && test "$(zig version)" = 0.17.0
COPY kit-lock.json /opt/vonk-build/kit-lock.json
RUN set -- $(python3 -c 'import json; d = json.load(open("/opt/vonk-build/kit-lock.json")); k, e = d["kit"], d["dependencies"]["engine"]; print(k["repo"], k["commit"], e["repo"], e["commit"])') \
 && fetch() { git init -q "$1" && git -C "$1" fetch -q --depth 1 --no-tags "https://github.com/$2.git" "$3" \
      && git -C "$1" checkout -q --detach FETCH_HEAD && test "$(git -C "$1" rev-parse HEAD)" = "$3"; } \
 && fetch /kit "$1" "$2" && fetch /src/tensorfold "$3" "$4"
WORKDIR /src/tensorfold
RUN git apply --index /kit/patches/tensorfold.patch \
 && tree=$(sed -n 's/^tree=\([0-9a-f]\{40\}\)$/\1/p' /kit/scripts/build.sh) && test -n "$tree" \
 && test "$(git write-tree)" = "$tree" \
 && test "$(zig version)" = "$(cat .zig-version)"
RUN zig build -Dgpu=spark -Dcpu=cortex_a725 -Dnvcc=/usr/local/cuda/bin/nvcc -Dstrip=true -j6 --summary failures \
 && install -D -m 0755 zig-out/native/bin/tensorfold-native /opt/tensorfold/bin/tensorfold-native \
 && mkdir -p /opt/tensorfold/licenses \
 && for f in LICENSE NOTICE LICENSES THIRD_PARTY_NOTICES.md; do if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/licenses/ || exit 1; fi; done
# Build-time sm_121 kernel scan (scan-sm121.py, docs/recipe-authoring.md) of the server. -Dgpu=spark embeds every
# kernel for the Spark only and has no separate fatbin install step.
COPY scan-sm121.py /opt/scan-sm121.py
RUN python3 /opt/scan-sm121.py /opt/tensorfold/bin/tensorfold-native

FROM docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04@sha256:6e43a6b02e5f16e4a715953be8b29c40acbe84aed11a61357ef0fc899967fbd9
LABEL org.opencontainers.image.source="https://github.com/ashhart/Qwen3.8-Flash-Next-2x-DGX-Sparks" \
      org.opencontainers.image.revision="8ae14002b9084cb780ae0e3e734c965e271c4fc2" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends libcublas-13-0=13.1.1.3-1 libnccl2=2.30.7-1+cuda13.3 libibverbs1 ibverbs-providers python3 socat \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold/ /opt/tensorfold/
COPY licenses /opt/vonk/licenses
RUN ! ldd /opt/tensorfold/bin/tensorfold-native | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 tensorfold-serve tensorfold-loopback /opt/vonk/bin/
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
