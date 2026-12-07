FROM docker.io/lmsysorg/sglang@sha256:1f176b3a1dd1205d2a462ab80ea9fc17769a32e53cb6f3c690efa2dc2c384977

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's images/sglang-omni: SGLang-Omni for Fish Audio Drama 3 on a DGX Spark (GB10, arm64, CUDA 13),
# the kit's five changes to upstream docker/Dockerfile @22d4ace kept: no amd64-only flashinfer-cache stage
# (FlashInfer compiles for SM121 on the first start), sglang-omni at a pinned commit, only the fishaudio
# extra, OpenFst 1.8.3 built from source for pynini, and Drama 3's sampling defaults in the S2 Pro
# playground. The kit's SGLang base is pinned by digest; UCX and sglang-omni are git checkouts of the
# commits it pins, as here. The OpenFst tarball is now checked against its SHA-256. No weights inside. We
# add the launcher and the runtime user.
ARG OMNI_COMMIT=22d4ace88f9547777b819a69d7691204bb9ce847
ARG UCX_COMMIT=d8e50df6651b9ea5b76f23aee0aefbf053a4137a

RUN apt-get update && apt-get install -y --no-install-recommends sox && rm -rf /var/lib/apt/lists/*

# upstream's UCX build, unchanged
RUN git clone --filter=blob:none https://github.com/openucx/ucx.git /tmp/ucx \
    && git -C /tmp/ucx checkout "${UCX_COMMIT}" \
    && cd /tmp/ucx \
    && ./autogen.sh \
    && ./contrib/configure-release-mt \
        --enable-shared \
        --disable-static \
        --disable-doxygen-doc \
        --enable-optimizations \
        --enable-cma \
        --enable-devel-headers \
        --with-cuda=/usr/local/cuda \
        --with-verbs \
        --with-dm \
        --prefix=/usr/local \
    && make -j"$(nproc)" \
    && make install-strip \
    && ldconfig \
    && rm -rf /tmp/ucx

ARG OPENFST_VERSION=1.8.3
ARG OPENFST_SHA256=077714159d5cf3e38a80b6c6656d3ccc2c8b8b6c50bb41bb65c5fec10796bf53
RUN curl -fsSL -o /tmp/openfst.tar.gz https://www.openfst.org/twiki/pub/FST/FstDownload/openfst-${OPENFST_VERSION}.tar.gz \
    && echo "${OPENFST_SHA256}  /tmp/openfst.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/openfst.tar.gz -C /tmp && rm /tmp/openfst.tar.gz \
    && cd /tmp/openfst-${OPENFST_VERSION} \
    && ./configure --enable-grm --prefix=/usr/local \
    && make -j"$(nproc)" \
    && make install \
    && ldconfig \
    && rm -rf /tmp/openfst-${OPENFST_VERSION}

# Build-time sm_121 kernel scan (scan-sm121.py) over the UCX libraries this layer compiles against CUDA; any of
# them with device code must carry a loadable image. Not covered: the SGLang base image's kernels, as it publishes
# them, and FlashInfer's kernels, which compile for SM121 at the first start.
COPY scan-sm121.py /opt/scan-sm121.py
RUN set -eux; python3 /opt/scan-sm121.py /usr/local/lib/libuc*.so* /usr/local/lib/ucx/*.so*; rm /opt/scan-sm121.py

RUN git clone --filter=blob:none https://github.com/sgl-project/sglang-omni.git /opt/sglang-omni \
    && git -C /opt/sglang-omni checkout "${OMNI_COMMIT}"
RUN cd /opt/sglang-omni \
    && python3 -c 'import tomllib; print("\n".join(tomllib.load(open("pyproject.toml","rb"))["tool"]["uv"]["override-dependencies"]))' > /tmp/ov.txt \
    && uv pip install --python /opt/sglang/bin/python3 --no-build-isolation --overrides /tmp/ov.txt \
         -r pyproject.toml --extra fishaudio \
    && uv pip install --python /opt/sglang/bin/python3 --no-deps --reinstall flashinfer-python==0.6.18 \
    && python3 -m pip uninstall -y flashinfer-cubin flashinfer-jit-cache \
    && python3 -m pip install --no-deps --no-build-isolation -e /opt/sglang-omni \
    && rm /tmp/ov.txt

# The kit sets FLASHINFER_WORKSPACE_BASE=/root (it runs as root); the runtime user keeps the JIT cache in
# the writable cache below instead.
ENV FLASHINFER_JIT_DEBUG=0
# llama.cpp must load the same NCCL as Torch, not the older system copy (upstream)
ENV LD_LIBRARY_PATH=/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib:${LD_LIBRARY_PATH}
WORKDIR /opt/sglang-omni

# change 5: Drama 3's sampling defaults in the S2 Pro playground (Top K is 30 in both)
RUN sed -i -e '/label="Temperature"/,/value=/ s/value=0.8/value=1.0/' \
           -e '/label="Top P"/,/value=/ s/value=0.8/value=0.9/' \
    /opt/sglang-omni/playground/s2pro/ui.py

COPY --chmod=0755 pytorch-server /opt/vonk/bin/pytorch-server
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer
WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
