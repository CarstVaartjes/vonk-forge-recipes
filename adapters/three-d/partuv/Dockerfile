FROM nvcr.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37

LABEL org.opencontainers.image.source="https://github.com/EricWang12/PartUV" \
      org.opencontainers.image.revision="46bad07092a9396f00d7e04ea90369ded7de3d18" \
      org.opencontainers.image.licenses="Apache-2.0 AND LicenseRef-NVIDIA-License" \
      io.vonk.adapter="partuv" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST="12.0"

COPY requirements.lock /tmp/requirements.lock
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        blender \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        libcgal-dev \
        libegl1 \
        libgl1 \
        libgomp1 \
        libtbb-dev \
        libyaml-cpp-dev \
        ninja-build \
        python3 \
        python3-dev \
        python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --requirement /tmp/requirements.lock \
    && printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/requirements.lock /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

COPY patches/prepare_upstream.py /tmp/prepare_upstream.py
COPY scan-sm121.py /tmp/scan-sm121.py

# Fetch PartUV at the pinned commit, its four external header libraries, and easy_profiler
# (which upstream references as a shared library omitted from git), patch CMake for aarch64 +
# CUDA 13 sm_120, replace torch_scatter with pure PyTorch scatter_reduce, compile partuv, and
# scan the built extension for sm_121-loadable device code.
RUN mkdir -p /tmp/partuv-src/extern/json /tmp/partuv-src/extern/eigen-3.4.0 \
        /tmp/partuv-src/extern/libigl /tmp/partuv-src/extern/stb /tmp/easy-profiler-src \
    && curl --fail --location --retry 5 \
        https://codeload.github.com/EricWang12/PartUV/tar.gz/46bad07092a9396f00d7e04ea90369ded7de3d18 \
        --output /tmp/partuv.tar.gz \
    && echo "8f8e3199eb3f4ccd9a887b16fbb096de89478ec5eac08ea9fde1b0db9695475b  /tmp/partuv.tar.gz" | sha256sum --check --strict \
    && tar --extract --gzip --file /tmp/partuv.tar.gz --strip-components=1 --directory /tmp/partuv-src \
    && curl --fail --location --retry 5 \
        https://codeload.github.com/yse/easy_profiler/tar.gz/v2.1.0 \
        --output /tmp/easy_profiler.tar.gz \
    && echo "fabf95d59ede9da4873aebd52ef8a762fa8578dcdbcc6d7cdd811b5a7c3367ad  /tmp/easy_profiler.tar.gz" | sha256sum --check --strict \
    && tar --extract --gzip --file /tmp/easy_profiler.tar.gz --strip-components=1 --directory /tmp/easy-profiler-src \
    && curl --fail --location --retry 5 \
        https://codeload.github.com/nlohmann/json/tar.gz/v3.11.3 \
        --output /tmp/json.tar.gz \
    && echo "0d8ef5af7f9794e3263480193c491549b2ba6cc74bb018906202ada498a79406  /tmp/json.tar.gz" | sha256sum --check --strict \
    && tar --extract --gzip --file /tmp/json.tar.gz --strip-components=1 --directory /tmp/partuv-src/extern/json \
    && curl --fail --location --retry 5 \
        https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz \
        --output /tmp/eigen.tar.gz \
    && echo "8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72  /tmp/eigen.tar.gz" | sha256sum --check --strict \
    && tar --extract --gzip --file /tmp/eigen.tar.gz --strip-components=1 --directory /tmp/partuv-src/extern/eigen-3.4.0 \
    && curl --fail --location --retry 5 \
        https://codeload.github.com/libigl/libigl/tar.gz/v2.5.0 \
        --output /tmp/libigl.tar.gz \
    && echo "1d9d8c3a3a6a269cf22612bbe24d7fd1c5f84838231d299d712969ad294f945f  /tmp/libigl.tar.gz" | sha256sum --check --strict \
    && tar --extract --gzip --file /tmp/libigl.tar.gz --strip-components=1 --directory /tmp/partuv-src/extern/libigl \
    && curl --fail --location --retry 5 \
        https://codeload.github.com/nothings/stb/tar.gz/f75e8d1cad7d90d72ef7a4661f1b994ef78b4e31 \
        --output /tmp/stb.tar.gz \
    && echo "bc6ccf08bec08fea8ef423c7117dca06d2f62d2b27c5485f6865584b533fa7fa  /tmp/stb.tar.gz" | sha256sum --check --strict \
    && tar --extract --gzip --file /tmp/stb.tar.gz --strip-components=1 --directory /tmp/partuv-src/extern/stb \
    && rm -rf /tmp/partuv-src/extern/easy_profiler \
    && cmake -S /tmp/easy-profiler-src -B /tmp/easy-profiler-build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/tmp/partuv-src/extern/easy_profiler \
        -DEASY_PROFILER_NO_GUI=ON \
        -DEASY_PROFILER_NO_SAMPLES=ON \
        -DBUILD_SHARED_LIBS=ON \
    && cmake --build /tmp/easy-profiler-build -j4 \
    && cmake --install /tmp/easy-profiler-build \
    && python3 /tmp/prepare_upstream.py /tmp/partuv-src \
    && CMAKE_ARGS="-DCMAKE_PREFIX_PATH=/tmp/partuv-src/extern/easy_profiler -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)" \
       python3 -m pip install --break-system-packages --no-cache-dir --no-build-isolation --no-deps /tmp/partuv-src \
    && python3 /tmp/scan-sm121.py --require "$(python3 -c 'import partuv._core as c; print(c.__file__)')" \
    && rm -rf /tmp/partuv-src /tmp/easy-profiler-src /tmp/easy-profiler-build \
        /tmp/*.tar.gz /tmp/prepare_upstream.py /tmp/scan-sm121.py

COPY run.py pack_atlas.py glb_validation.py LICENSE /opt/vonk/source/

# Build-time import, CLI contract, and weights_only CfgNode unpickling smoke (no GPU, no weights).
RUN PYTHONPATH=/opt/vonk/source python3 -c "import io, run, torch, partuv; from yacs.config import CfgNode; from partuv.preprocess_utils.partfield_official.run_PF import PFInferenceModel; from vonk_agent_protocol.job_inputs import RecipeJobInputManifest; args = run._arguments(['--entrypoint', '/opt/vonk/source/run.py', '--output-mime', 'model/gltf-binary', '--threshold', '1.25', '--method', 'abf', '--seed', '42', '--output-dir', '/outputs']); assert args.entrypoint == run.ENTRYPOINT and args.output_mime == run.OUTPUT_MIME; buf = io.BytesIO(); torch.save({'state_dict': {'w': torch.zeros(1)}, 'cfg': CfgNode({'a': 1, 'nested': CfgNode({'b': 2, 'c': [3, 4]})})}, buf); buf.seek(0); ctx = torch.serialization.safe_globals(run.CHECKPOINT_GLOBALS); ctx.__enter__(); out = torch.load(buf, map_location='cpu', weights_only=True); ctx.__exit__(None, None, None); assert dict(out['cfg']) == {'a': 1, 'nested': {'b': 2, 'c': [3, 4]}}" \
    && blender --version \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown 10001:10001 /outputs

USER 10001:10001
ENTRYPOINT []
