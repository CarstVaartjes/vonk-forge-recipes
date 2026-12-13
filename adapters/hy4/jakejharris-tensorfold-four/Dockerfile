# jakejharris's JJH HY4 four-Spark kit (jakejharris/jjh-hy4-dgx-spark 356028cb, serve/build_release.sh and serve/BUILD.md).
# The kit publishes no image: serve/build_release.sh builds the engine on a Spark inside nvcr.io/nvidia/pytorch:26.07-py3 and the
# launcher mounts the result into that container. This file is that build, pinned: public TensorFold from ashhart (commit 2cee7d93,
# locked in kit-lock.json) plus the kit's serve/patches/0001-hy4-port.patch (vendored, checked by SHA-256), Zig 0.17.0 and CUDA 13 from
# the NGC image, for aarch64 and sm_121, built as the kit builds it: tp_mailbox.fatbin with nvcc, then `zig build fatbins native
# -Dstrip=true -Doptimize=fast -Dsm=121 -Dtp-fatbin=...` installed under /opt/tensorfold/zig-out, the path the kit's ring.env names for
# TENSORFOLD_BIN. The kit's build does not make libtfgrammar (structured output and required tool calls answer HTTP 400), the image
# decoders (the launch serves no images) or the oracle and boundary tools (the launch does not run them), so none is built here.
# The kit pins its build to the Cortex-A725 cores 0 to 4 (taskset) and checks the binary for `ldapur`; a build host's cores are not a
# Spark's, so this build does neither and follows the other from-source TensorFold adapters, which build for the host they run on.
# The thin Controller layer on top is the shell entrypoint, the licence texts and the non-root user.
FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3 AS build
RUN curl -fsSL -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && /opt/zig/zig version
RUN curl -fsSL https://codeload.github.com/ashhart/TensorFold/tar.gz/2cee7d938a5f72f89ce2062c69e705b4dd74c7ce -o /tmp/tensorfold.tar.gz \
 && echo "18fe972a493db3456332fbbacbd28294139d41af3fb1e7aadb5fc0d27ef202e3  /tmp/tensorfold.tar.gz" | sha256sum -c - \
 && mkdir /tensorfold \
 && tar -xzf /tmp/tensorfold.tar.gz --strip-components=1 -C /tensorfold \
 && rm /tmp/tensorfold.tar.gz
# serve/patches/0001-hy4-port.patch, applied in the engine's root (serve/build_release.sh: git apply --check, then git apply).
COPY serve/patches /opt/tf-patches
RUN echo "dc48e8aa529a214878c3cc8ca4ac3fc1d17e34b6925ad8d062931c5a87a2a30b  /opt/tf-patches/0001-hy4-port.patch" | sha256sum -c - \
 && cd /tensorfold \
 && git apply --check /opt/tf-patches/0001-hy4-port.patch \
 && git apply /opt/tf-patches/0001-hy4-port.patch
# The four-rank RoCE mailbox kernels the relay loads (TF_TP_KERNEL_IMAGE), with the kit's three gencodes, then the release build.
RUN mkdir -p /opt/tensorfold/images /opt/tensorfold/zig-out \
 && cd /tensorfold \
 && /usr/local/cuda/bin/nvcc -fatbin -O3 -std=c++17 \
      -gencode=arch=compute_120,code=sm_120 -gencode=arch=compute_121,code=sm_121 -gencode=arch=compute_90,code=compute_90 \
      -o /opt/tensorfold/images/tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu \
 && /opt/zig/zig build fatbins native -Dstrip=true -Doptimize=fast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 \
      -Dtp-fatbin=/opt/tensorfold/images/tp_mailbox.fatbin -p /opt/tensorfold/zig-out -j2 \
 && test -x /opt/tensorfold/zig-out/native/bin/tensorfold-native
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold \
 && for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done
# Build-time sm_121 kernel scan (scan-sm121.py: cubins sm_121[af] / sm_120[f], PTX not arch-specific and <= 121, or sm_121a;
# every file with device code needs a loadable image; each file's listing is echoed). Covered: every kernel image the Zig build embeds
# (the `fatbins` step installs those exact files, each required to carry a loadable image), the mailbox image the relay loads and
# tensorfold-native itself. Not covered: a runtime JIT of kernels the binary does not embed.
COPY scan-sm121.py /opt/scan-sm121.py
RUN ls /opt/tensorfold/zig-out/fatbin/*.fatbin >/dev/null \
 && python3 /opt/scan-sm121.py $(for f in /opt/tensorfold/zig-out/fatbin/*.fatbin /opt/tensorfold/images/tp_mailbox.fatbin; do echo --require $f; done) \
      /opt/tensorfold/zig-out/native/bin/tensorfold-native

FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3
LABEL org.opencontainers.image.source="https://github.com/jakejharris/jjh-hy4-dgx-spark" \
      org.opencontainers.image.revision="356028cbb708f5a858a6934c252e2404a673cd72" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1" \
      tf.kernels=embedded
COPY --from=build /opt/tensorfold/zig-out/native /opt/tensorfold/zig-out/native
COPY --from=build /opt/tensorfold/images /opt/tensorfold/images
COPY --from=build /opt/tensorfold/share /opt/tensorfold/share
COPY licenses /opt/vonk/licenses
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN test -x /opt/tensorfold/zig-out/native/bin/tensorfold-native \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The engine's kernels are embedded in the binary; only the driver's compute cache and the engine's own measured window
# costs are written, under the platform's writable /outputs/cache.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
