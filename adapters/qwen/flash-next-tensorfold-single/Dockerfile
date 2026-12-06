# MiaAI-Lab's Qwen3.8 Flash Next / one DGX Spark / TensorFold kit (MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold 4238157b, MIT).
# The kit publishes no image of its v1.2.7 patch set (scripts/config.sh: IMAGE_DIGEST is empty): scripts/prepare.sh builds it locally with
# an inline Dockerfile. This file is that build, pinned: TensorFold v1.2.7 (commit 93a2e93e, locked in kit-lock.json) plus the kit's patches
# 0001 to 0013 (vendored), Zig 0.17.0, libjpeg-turbo 3.1.4.1 and libwebp's decoder (images), PDFium from the pypdfium2 5.14.0 wheel (PDF parts),
# libtfvideo over a static FFmpeg 9.0.2 built by TensorFold's own script (video), and libtfgrammar from TensorFold's v1.2.7 release archive
# (structured output), on the nvcr.io/nvidia/pytorch:26.07-py3 the kit builds on, each download checked against the kit's SHA-256, with a
# build-time sm_121 kernel scan after. The thin Controller layer on top is the launcher wrapper, the licence texts and the non-root user.
FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3 AS codecs
RUN mkdir -p /src /opt/codecs \
 && cd /src \
 && curl -fsSL --retry 3 -o jt.tar.gz https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz \
 && echo "ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022  jt.tar.gz" | sha256sum -c - \
 && tar -xzf jt.tar.gz \
 && cmake -S libjpeg-turbo-3.1.4.1 -B jt-build -DCMAKE_BUILD_TYPE=Release -DENABLE_SHARED=ON -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON -DCMAKE_INSTALL_PREFIX=/opt/codecs/jpeg -DCMAKE_INSTALL_LIBDIR=lib \
 && cmake --build jt-build -j"$(nproc)" \
 && cmake --install jt-build \
 && test -e /opt/codecs/jpeg/lib/libturbojpeg.so.0
RUN cd /src \
 && curl -fsSL --retry 3 -o webp.tar.gz https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz \
 && echo "e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564  webp.tar.gz" | sha256sum -c - \
 && tar -xzf webp.tar.gz \
 && cd libwebp-1.6.0 \
 && ./configure --prefix=/opt/codecs/webp --enable-libwebpdecoder --disable-static --disable-gl --disable-sdl --disable-png --disable-jpeg --disable-tiff --disable-gif --disable-wic \
 && make -j"$(nproc)" \
 && make install \
 && test -e /opt/codecs/webp/lib/libwebpdecoder.so.3
# PDFium (PDF document parts, --vision-pdf) is the library the pinned pypdfium2 aarch64 wheel ships, with the licence files that ship beside it.
RUN mkdir -p /opt/codecs/pdfium/lib /opt/codecs/pdfium/licenses \
 && cd /src \
 && curl -fsSL --retry 3 -o pypdfium2.whl https://files.pythonhosted.org/packages/92/b4/0c31aa51887cd6cd032191dfe010a6d01ed43cf03204cfbd2184ebe4b715/pypdfium2-5.14.0-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.whl \
 && echo "f1b696e6901e16f114a2ec6332e5e3f8f5033a901614ead28499ab18ca6024f5  pypdfium2.whl" | sha256sum -c - \
 && python3 -c 'import os, zipfile; z = zipfile.ZipFile("pypdfium2.whl"); open("/opt/codecs/pdfium/lib/libpdfium.so", "wb").write(z.read("pypdfium2_raw/libpdfium.so")); [[os.makedirs(os.path.dirname(p) or ".", exist_ok=True), open(p, "wb").write(z.read(n))] for n in z.namelist() if "/licenses/" in n for p in [os.path.join("/opt/codecs/pdfium/licenses", n.split("/licenses/", 1)[1])]]' \
 && test -s /opt/codecs/pdfium/lib/libpdfium.so \
 && test -s /opt/codecs/pdfium/licenses/LICENSES/BSD-3-Clause.txt

FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3 AS grammar
# libtfgrammar.so (structured output, required tool calls) comes prebuilt from TensorFold's v1.2.7 release archive, with xgrammar's notices.
RUN mkdir -p /opt/tfrel \
 && cd /tmp \
 && curl -fsSL --retry 3 -o tf-rel.tar.gz https://github.com/ashhart/TensorFold/releases/download/v1.2.7/tensorfold-1.2.7-linux-aarch64.tar.gz \
 && echo "250b7cd3d1aa2685cbf011f501c4f10bbff44c6ccd876dc63a7a4bbf337ed01b  tf-rel.tar.gz" | sha256sum -c - \
 && tar -xzf tf-rel.tar.gz -C /opt/tfrel --strip-components=1 \
      tensorfold-1.2.7-linux-aarch64/lib/libtfgrammar.so \
      tensorfold-1.2.7-linux-aarch64/LICENSES/xgrammar-Apache-2.0.txt \
      tensorfold-1.2.7-linux-aarch64/LICENSES/xgrammar-NOTICE.txt \
      tensorfold-1.2.7-linux-aarch64/LICENSES/dlpack-Apache-2.0.txt \
 && test -s /opt/tfrel/lib/libtfgrammar.so

FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3 AS build
RUN curl -fsSL -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && /opt/zig/zig version
RUN curl -fsSL https://codeload.github.com/ashhart/TensorFold/tar.gz/93a2e93ecebff8aa52b88e58c5dd222516e69c5f -o /tmp/tensorfold.tar.gz \
 && echo "d5c11971e9f20d549ae741fecb353bb762f0a4de4d5b0f17f23722754ae5f851  /tmp/tensorfold.tar.gz" | sha256sum -c - \
 && mkdir /tensorfold \
 && tar -xzf /tmp/tensorfold.tar.gz --strip-components=1 -C /tensorfold \
 && rm /tmp/tensorfold.tar.gz
# patches/*.patch, in file name order, applied in the engine's root (scripts/prepare.sh).
COPY patches /opt/tf-patches
RUN cd /tensorfold \
 && for p in /opt/tf-patches/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; done
# Video input is TensorFold's libtfvideo.so over a static FFmpeg 9.0.2: TensorFold's tools/zig/build_ffmpeg.sh builds it (decoders only, --disable-network,
# --disable-programs); the release tarball is fetched and checked here, and its source directory handed to the script, which then skips its own download.
RUN mkdir -p /tmp/ffmpeg \
 && cd /tmp/ffmpeg \
 && curl -fsSL --retry 3 -o ffmpeg.tar.xz https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz \
 && echo "8c3850283eb25fa026482078a04051e0be17347b09ef81a0849bec15a96e002e  ffmpeg.tar.xz" | sha256sum -c - \
 && tar -xJf ffmpeg.tar.xz \
 && /tensorfold/tools/zig/build_ffmpeg.sh /opt/ffmpeg /tmp/ffmpeg \
 && mkdir -p /opt/ffmpeg/share/doc/ffmpeg/objects \
 && cp ffmpeg-9.0.2/COPYING.LGPLv2.1 ffmpeg-9.0.2/LICENSE.md /opt/ffmpeg/share/doc/ffmpeg/ \
 && cp /opt/ffmpeg/lib/*.a /opt/ffmpeg/share/doc/ffmpeg/objects/ \
 && rm -rf /tmp/ffmpeg
# fatbins, native and video only (the kernels are embedded in tensorfold-native). libtfvideo.so moves from native/lib to libexec/tfvideo, off every path the
# server probes: only a launch that asks for video (tensorfold-serve) puts that directory on the loader's path.
RUN cd /tensorfold \
 && /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Doptimize=fast -Dffmpeg=/opt/ffmpeg --prefix /opt/tensorfold -j"$(nproc)" fatbins native video \
 && test -x /opt/tensorfold/native/bin/tensorfold-native \
 && test -s /opt/tensorfold/native/lib/libtfvideo.so \
 && mkdir -p /opt/tensorfold/libexec/tfvideo \
 && mv /opt/tensorfold/native/lib/libtfvideo.so /opt/tensorfold/libexec/tfvideo/libtfvideo.so \
 && test ! -e /opt/tensorfold/native/lib/libtfvideo.so
RUN mkdir -p /opt/tensorfold/share/doc/tensorfold && cd /tensorfold \
 && for f in LICENSE LICENSE.md LICENSES NOTICE THIRD_PARTY_NOTICES.md; do \
      if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done \
 && cp -a /opt/ffmpeg/share/doc/ffmpeg /opt/tensorfold/share/doc/ffmpeg
# Build-time sm_121 kernel scan (scan-sm121.py: cubins sm_121[af] / sm_120[f], PTX not arch-specific and <= 121, or sm_121a;
# every file with device code needs a loadable image; each file's listing is echoed). Covered: tensorfold-native, whose kernels the
# Zig build embeds as fatbins (the `fatbins` install step above installs those exact images to /opt/tensorfold/fatbin, and every one
# is required to carry a loadable image), and the other shared libraries of the install. Not covered: a runtime JIT of kernels the
# binaries do not embed.
COPY scan-sm121.py /opt/scan-sm121.py
RUN ls /opt/tensorfold/fatbin/*.fatbin >/dev/null \
 && python3 /opt/scan-sm121.py $(for f in /opt/tensorfold/fatbin/*.fatbin; do echo --require $f; done) \
      $(find /opt/tensorfold/native -type f \( -name '*.so*' -o -name tensorfold-native \))

FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3
LABEL org.opencontainers.image.source="https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold" \
      org.opencontainers.image.revision="4238157bcddc62d38cdab876be2eea94c8cca8aa" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      ai.vonkforge.runtime-interface="v1" \
      tf.kernels=embedded
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=codecs /opt/codecs/jpeg/lib/libturbojpeg.so* /opt/tensorfold/lib/
COPY --from=codecs /opt/codecs/webp/lib/libwebpdecoder.so* /opt/tensorfold/lib/
COPY --from=codecs /opt/codecs/pdfium/lib/libpdfium.so /opt/tensorfold/lib/libpdfium.so
COPY --from=codecs /opt/codecs/pdfium/licenses /opt/tensorfold/share/doc/tensorfold/LICENSES-pdfium
# the engine looks for libtfgrammar.so in <binary dir>/../lib, i.e. next to native/bin
COPY --from=grammar /opt/tfrel/lib/libtfgrammar.so /opt/tensorfold/native/lib/libtfgrammar.so
COPY --from=grammar /opt/tfrel/LICENSES /opt/tensorfold/share/doc/tensorfold/LICENSES-grammar
RUN ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native
COPY licenses /opt/vonk/licenses
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN test -x "$(command -v tensorfold-native)" \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The engine's CUDA kernels are embedded in the image (tf.kernels=embedded); only the driver's compute cache is written, under the platform's /outputs/cache.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TMPDIR=/outputs/cache/tmp \
    TENSORFOLD_LIBTURBOJPEG=/opt/tensorfold/lib/libturbojpeg.so.0 \
    TENSORFOLD_LIBWEBP=/opt/tensorfold/lib/libwebpdecoder.so.3 \
    TENSORFOLD_LIBPDFIUM=/opt/tensorfold/lib/libpdfium.so
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
