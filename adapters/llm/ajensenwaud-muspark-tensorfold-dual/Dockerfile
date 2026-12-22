# ajensenwaud's Muspark kit, Muse Spark Open 816B on two DGX Sparks with TensorFold (BSD-3-Clause; patches Apache-2.0):
# https://github.com/ajensenwaud/muspark-2dgx/tree/64507b3e736470d8e7669359f05893cd789b0e8f
# The creator publishes no image. scripts/zig_prepare.sh applies the kit's patches-zig/ 0001 to 0005 to TensorFold main at the
# kit's commit and compiles the server and rank 1's follower for GB10 (sm_121) in the kit's BASE_IMAGE (Mia's GLM-5.3
# TensorFold image by digest: NVIDIA PyTorch 26.07, CUDA 13.3, NCCL 2.30.7) plus Zig 0.17.0. This file is that build, with the
# kit and engine commits from kit-lock.json (tools/recipes-cli kit-pins). The final stage is the same base with the build, as
# the kit runs it, plus the thin Controller layer: the launcher wrapper, the licence texts and the non-root user.
FROM ghcr.io/miaai-lab/glm-5.3-flash-exl3-2x-dgx-sparks-tensorfold@sha256:14f15591eae5d6a540f09218d3852068962fe5381371bbfefe0e9194cd834529 AS build
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz \
 && test "$(/opt/zig/zig version)" = 0.17.0
# The kit and TensorFold commits come from kit-lock.json, each checked by commit after the fetch.
COPY kit-lock.json /opt/vonk-build/kit-lock.json
RUN set -- $(python3 -c 'import json; d = json.load(open("/opt/vonk-build/kit-lock.json")); k, e = d["kit"], d["dependencies"]["engine"]; print(k["repo"], k["commit"], e["repo"], e["commit"])') \
 && fetch() { git init -q "$1" && git -C "$1" fetch -q --depth 1 "https://github.com/$2.git" "$3" \
      && git -C "$1" checkout -q --detach FETCH_HEAD && test "$(git -C "$1" rev-parse HEAD)" = "$3"; } \
 && fetch /kit "$1" "$2" && fetch /tensorfold "$3" "$4"
# zig_prepare.sh step 1: patches-zig/*.patch in file name order on the pinned commit (git apply, which gives the tree git am
# does), checked against the kit's patched tree (config.sh ZIG_TREE, read as data).
RUN cd /tensorfold \
 && for p in /kit/patches-zig/*.patch; do git apply --check "$p" && git apply "$p" || exit 1; done \
 && tree=$(sed -n 's/^ZIG_TREE="\([0-9a-f]\{40\}\)".*/\1/p' /kit/scripts/config.sh) && test -n "$tree" \
 && git add -A && test "$(git write-tree)" = "$tree" \
 && test "$(/opt/zig/zig version)" = "$(cat .zig-version)"
# zig_prepare.sh step 3: the server, rank 1's follower and the kit's check that the build holds the RoCE mailbox kernel
# (tf-tp-test kernel), with the image's nvcc. The kit builds TensorFold's whole default install beside the server; only the
# tools named here are used. The `fatbins` step is added for the scan below only: it installs the kernels the build embeds.
RUN cd /tensorfold && NVCC=$(command -v nvcc) && ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache \
      /opt/zig/zig build fatbins native tf-muse tf-tp-test -Dnvcc="$NVCC" -Dtp-nvcc="$NVCC" -Dsm=121 \
      --prefix /opt/tensorfold --summary failures \
 && for b in native/bin/tensorfold-native bin/tf-muse; do test -x "/opt/tensorfold/$b" || exit 1; done \
 && /opt/tensorfold/bin/tf-tp-test kernel && rm /opt/tensorfold/bin/tf-tp-test \
 && mkdir -p /opt/tensorfold/share/doc/tensorfold \
 && for f in LICENSE NOTICE LICENSES THIRD_PARTY_NOTICES.md; do if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done \
 && rm -rf /tmp/zig-cache
# Build-time sm_121 kernel scan (scan-sm121.py: cubins sm_121[af] / sm_120[f], PTX not arch-specific and <= 121, or sm_121a;
# every file with device code needs a loadable image; each file's listing is echoed). Covered: the kernels the Zig build embeds
# as fatbins (installed to /opt/tensorfold/fatbin, every one required to carry a loadable image) and the two executables.
# Not covered: a runtime JIT of kernels the binaries do not embed.
COPY scan-sm121.py /opt/scan-sm121.py
RUN ls /opt/tensorfold/fatbin/*.fatbin >/dev/null \
 && python3 /opt/scan-sm121.py $(for f in /opt/tensorfold/fatbin/*.fatbin; do echo --require "$f"; done) \
      /opt/tensorfold/native/bin/tensorfold-native /opt/tensorfold/bin/tf-muse

FROM ghcr.io/miaai-lab/glm-5.3-flash-exl3-2x-dgx-sparks-tensorfold@sha256:14f15591eae5d6a540f09218d3852068962fe5381371bbfefe0e9194cd834529
LABEL org.opencontainers.image.source="https://github.com/ajensenwaud/muspark-2dgx" \
      org.opencontainers.image.revision="64507b3e736470d8e7669359f05893cd789b0e8f" \
      org.opencontainers.image.licenses="BSD-3-Clause AND Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY licenses /opt/vonk/licenses
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /opt/tensorfold/bin/tf-muse /usr/local/bin/ \
 && ! ldd /opt/tensorfold/native/bin/tensorfold-native /opt/tensorfold/bin/tf-muse | grep -v -E 'libcuda|libnvidia' | grep "not found" \
 && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
