FROM nvcr.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37

LABEL org.opencontainers.image.source="https://github.com/Seed3D/Puppeteer" \
      org.opencontainers.image.revision="1c0f9fc6ad209667a0ec5ceac9b59964938a8b51" \
      org.opencontainers.image.licenses="Apache-2.0 AND GPL-3.0-only AND LicenseRef-NVIDIA-License" \
      io.vonk.adapter="puppeteer" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST=12.1

COPY requirements.lock requirements-sdist.txt /tmp/
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

# flash-attn 2.8.3.post1 compiles from source (no aarch64 CUDA 13 wheel); build sm_120 only
# (runs on GB10 sm_121) with two parallel jobs (matching adapters/three-d/skintokens).
# mesh2sdf 1.1.0 is a pure C++/pybind11 sdist (no CUDA). Both sdist hashes are pinned in
# requirements-sdist.txt and installed with --no-deps --no-build-isolation --require-hashes.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        build-essential \
        ca-certificates \
        curl \
        ninja-build \
        python3 \
        python3-dev \
        python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --ignore-installed --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --requirement /tmp/requirements.lock \
    && MAX_JOBS=2 FLASH_ATTN_CUDA_ARCHS=120 FLASH_ATTENTION_FORCE_BUILD=TRUE \
       python3 -m pip install --break-system-packages --no-cache-dir \
        --no-deps --no-build-isolation --require-hashes \
        --requirement /tmp/requirements-sdist.txt \
    && cuobjdump --list-elf "$(python3 -c 'import torch; import flash_attn_2_cuda as c; print(c.__file__)')" | grep --quiet -E 'sm_12[01]\.' \
    && printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/requirements.lock /tmp/requirements-sdist.txt /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

# Fetch Puppeteer and its two pinned rigging submodules (Michelangelo, PartField) plus OPT-350m config.json.
RUN curl --fail --location --retry 5 \
        https://codeload.github.com/Seed3D/Puppeteer/tar.gz/1c0f9fc6ad209667a0ec5ceac9b59964938a8b51 \
        --output /tmp/puppeteer.tar.gz \
    && echo "cfecc7b595237e6be3488dc7413424c91bc996bd38ddec627d40006ed05b8a7a  /tmp/puppeteer.tar.gz" | sha256sum --check --strict \
    && mkdir -p /opt/puppeteer \
    && tar --extract --gzip --file /tmp/puppeteer.tar.gz --strip-components=1 --directory /opt/puppeteer \
    && rm /tmp/puppeteer.tar.gz \
    && curl --fail --location --retry 5 \
        https://codeload.github.com/ChaoyueSong/Michelangelo/tar.gz/c88949f294fffccf40b191357ce669cae8694fd9 \
        --output /tmp/michelangelo.tar.gz \
    && echo "b6373910c8c81d532362377191b1994d3f4f607f67e005f751ddb8ee6dfcb1f8  /tmp/michelangelo.tar.gz" | sha256sum --check --strict \
    && mkdir -p /opt/puppeteer/skeleton/third_partys/Michelangelo \
    && tar --extract --gzip --file /tmp/michelangelo.tar.gz --strip-components=1 \
        --directory /opt/puppeteer/skeleton/third_partys/Michelangelo \
    && rm /tmp/michelangelo.tar.gz \
    && curl --fail --location --retry 5 \
        https://codeload.github.com/ChaoyueSong/PartField/tar.gz/9bdf4770bef0163e277ee8fd85644642ab6f6b2b \
        --output /tmp/partfield.tar.gz \
    && echo "2c2e7543c896cafc84d3f087cc1c304e33fe0c15c540e339ffd769f35999e39a  /tmp/partfield.tar.gz" | sha256sum --check --strict \
    && mkdir -p /opt/puppeteer/skinning/third_partys/PartField \
    && tar --extract --gzip --file /tmp/partfield.tar.gz --strip-components=1 \
        --directory /opt/puppeteer/skinning/third_partys/PartField \
    && rm /tmp/partfield.tar.gz \
    && mkdir -p /opt/puppeteer/models/opt-350m \
    && curl --fail --location --retry 5 \
        https://huggingface.co/facebook/opt-350m/resolve/08ab08cc4b72ff5593870b5d527cf4230323703c/config.json \
        --output /opt/puppeteer/models/opt-350m/config.json \
    && echo "3ec75df0e166476e342cf95226ba775d8155449a7b1e430728b3ca26b425e4ab  /opt/puppeteer/models/opt-350m/config.json" | sha256sum --check --strict \
    && ln -s /opt/puppeteer/skeleton/third_partys/Michelangelo /opt/puppeteer/skinning/third_partys/Michelangelo \
    && mkdir -p /opt/puppeteer/skeleton/third_partys/Michelangelo/checkpoints/aligned_shape_latents \
                /opt/puppeteer/skinning/third_partys/PartField/ckpt \
    && ln -s /models/michelangelo/checkpoints/aligned_shape_latents/shapevae-256.ckpt \
        /opt/puppeteer/skeleton/third_partys/Michelangelo/checkpoints/aligned_shape_latents/shapevae-256.ckpt \
    && ln -s /models/partfield/model_objaverse.ckpt \
        /opt/puppeteer/skinning/third_partys/PartField/ckpt/model_objaverse.ckpt

COPY run.py glb_validation.py /opt/vonk/source/

# Build-time import and weights_only checkpoint unpickling smoke (no GPU, no weights): verify both
# stages' upstream modules import cleanly with the adapter's exact stubs and each checkpoint's
# safe_globals allowlist unpickles its observed non-torch globals with weights_only=True.
RUN python3 -c "import torch, torchvision, transformers, flash_attn_2_cuda, mesh2sdf.core, skimage.measure, trimesh, pygltflib; from vonk_agent_protocol.job_inputs import RecipeJobInputManifest" \
    && python3 -c "import sys; sys.path[:0] = ['/opt/vonk/source', '/opt/puppeteer/skeleton']; import run; run.install_skeleton_stubs(); import skeleton_models.skeletongen, utils.save_utils, utils.mesh_to_pc, data_utils.save_npz" \
    && python3 -c "import sys; sys.path[:0] = ['/opt/vonk/source', '/opt/puppeteer/skinning']; import run; run.install_torch_scatter_shim(); run.install_partfield_stubs(); import skinning_models.models, utils.skin_data, utils.util" \
    && python3 -c "import argparse, io, sys, torch; sys.path.insert(0, '/opt/vonk/source'); import run; buf = io.BytesIO(); torch.save({'model': {'w': torch.zeros(1)}, 'args': argparse.Namespace(a=1)}, buf); buf.seek(0); ctx = torch.serialization.safe_globals(run._skeleton_skinning_checkpoint_globals()); ctx.__enter__(); out = torch.load(buf, map_location='cpu', weights_only=True); ctx.__exit__(None, None, None); assert out['args'].a == 1" \
    && python3 -c "import io, sys, torch; from yacs.config import CfgNode; sys.path.insert(0, '/opt/vonk/source'); import run; buf = io.BytesIO(); torch.save({'state_dict': {'w': torch.zeros(1)}, 'cfg': CfgNode({'a': 1, 'nested': CfgNode({'b': 2, 'c': [3, 4]})})}, buf); buf.seek(0); ctx = torch.serialization.safe_globals(run._partfield_checkpoint_globals()); ctx.__enter__(); out = torch.load(buf, map_location='cpu', weights_only=True); ctx.__exit__(None, None, None); assert dict(out['cfg']) == {'a': 1, 'nested': {'b': 2, 'c': [3, 4]}}" \
    && python3 -c "import collections, io, sys, numpy as np, torch; from omegaconf import OmegaConf; sys.path.insert(0, '/opt/vonk/source'); import run; buf = io.BytesIO(); torch.save({'state_dict': {'w': torch.zeros(1)}, 'dd': collections.defaultdict(dict, {'k': 1}), 'dl': collections.defaultdict(list, {'m': [1]}), 'di': collections.defaultdict(int, {'n': 2}), 'dt': np.dtype('float64'), 'sc': np.float64(1.5), 'cfg': OmegaConf.create({'a': 1, 'b': [2, 3]})}, buf, pickle_protocol=2); buf.seek(0); ctx = torch.serialization.safe_globals(run._michelangelo_checkpoint_globals()); ctx.__enter__(); out = torch.load(buf, map_location='cpu', weights_only=True); ctx.__exit__(None, None, None); assert out['dd']['k'] == 1 and out['dl']['m'] == [1] and out['di']['n'] == 2 and out['dt'] == np.dtype('float64') and out['sc'] == np.float64(1.5) and out['cfg']['b'][1] == 3" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown 10001:10001 /outputs

USER 10001:10001
WORKDIR /opt/puppeteer
ENTRYPOINT []
