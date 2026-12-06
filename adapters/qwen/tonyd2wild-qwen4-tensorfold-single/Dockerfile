# tonyd2wild's Qwen4-35B-A3B-DGX-Spark kit at d7c3e1bf (MIT): its default tier, launch/tensorfold.sh PROFILE=lossless, serves
# RadixArk's NVFP4 checkpoint with the DFlash2 drafter on TensorFold's native CUDA engine (Apache-2.0). The kit publishes no
# image or binary: the creator builds keys' recipe (drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark) from source and
# measured the lossless tier on its first version, 439809da: upstream TensorFold c05d9ff3 (tensorfold-native 1.3.8) plus its
# four patches (tensorfold/docs/BUILD.md; the creator never ran keys' prebuilt binary). The build stage is keys' scripts/build.sh
# at that commit, step for step: the patches applied with `git am` on c05d9ff3, then Zig 0.17.0
# `zig build native -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dflashnext-shape=a3b`, with the same
# build's `fatbins` install added for the build-time sm_121 kernel scan. No grammar library is built, as in the creator's
# default binary (bin/ only): structured output and forced tool calls answer HTTP 400.
# Thin layer on top: the Controller launcher wrapper, the licence texts and the non-root user.
FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3 AS build
RUN fetch() { git init -q "$1" && git -C "$1" fetch -q --depth 1 "https://github.com/$2.git" "$3" \
      && git -C "$1" checkout -q --detach FETCH_HEAD && test "$(git -C "$1" rev-parse HEAD)" = "$3"; } \
 && fetch /tensorfold ashhart/TensorFold c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0 \
 && fetch /keys drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark 439809daba9d35e59a5f90e7071336007293f994 \
 && test "$(ls /keys/patches/*.patch | wc -l)" = 4
RUN curl -fsSL -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz \
 && /opt/zig/zig version | grep -q '^0\.17\.'
RUN cd /tensorfold \
 && git -c user.name=recipe -c user.email=recipe@localhost am /keys/patches/*.patch \
 && /opt/zig/zig build native fatbins -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dflashnext-shape=a3b \
      --prefix /opt/tensorfold -j"$(nproc)" \
 && test -x /opt/tensorfold/native/bin/tensorfold-native \
 && /opt/tensorfold/native/bin/tensorfold-native --version | grep -q "1.3.8"
# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md). Every kernel image the engine embeds (the `fatbins`
# install of this same build) must carry a loadable image, and so must any device code in the server binary.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN ls /opt/tensorfold/fatbin/*.fatbin >/dev/null \
 && python3 /opt/vonk-build/scan-sm121.py $(for f in /opt/tensorfold/fatbin/*.fatbin; do echo --require $f; done) \
      /opt/tensorfold/native/bin/tensorfold-native \
 && rm -rf /opt/tensorfold/fatbin
RUN mkdir -p /opt/licenses/tensorfold /opt/licenses/keys \
 && cp -a /tensorfold/LICENSE /tensorfold/NOTICE /tensorfold/THIRD_PARTY_NOTICES.md /tensorfold/LICENSES /opt/licenses/tensorfold/ \
 && cp -a /keys/LICENSE /keys/NOTICE /opt/licenses/keys/

FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3
LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark" \
      org.opencontainers.image.revision="d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      ai.vonkforge.runtime-interface="v1" \
      tf.kernels="embedded"
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=build /opt/licenses /opt/vonk/licenses
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN if ldd /opt/tensorfold/native/bin/tensorfold-native | grep "not found"; then exit 1; fi \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The engine's CUDA kernels are embedded in the binary (tf.kernels=embedded). It writes its measured verify costs under
# $HOME/.cache/tensorfold and the driver its compute cache, both under the platform's writable /outputs/cache; the launcher
# builds the kit's serve folder of links under $TMPDIR.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
