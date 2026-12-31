FROM nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962

LABEL org.opencontainers.image.source="https://github.com/VAST-AI-Research/UniRig" \
      org.opencontainers.image.revision="6793c6640ff01c8fb389f3993434124bb43d2933" \
      org.opencontainers.image.licenses="MIT AND GPL-3.0-only" \
      io.vonk.adapter="unirig" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

COPY requirements.lock /tmp/requirements.lock
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl
# build-essential and python3-dev: Triton JIT needs a compiler and Python.h in every
# CUDA runtime image that pip-installs torch (tests/recipes/test_job_runtime_toolchain.py).
# spconv/cumm, flash-attn, torch_scatter, torch_cluster, open3d, pyrender, and bpy are
# replaced by pure-PyTorch/pure-NumPy shims in run.py; nothing compiles CUDA kernels.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        build-essential \
        python3-dev \
        ca-certificates \
        curl \
        python3 \
        python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --ignore-installed --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --requirement /tmp/requirements.lock \
    && printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/requirements.lock /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

# Fetch pinned UniRig source tarball and OPT-350m config.json (no OPT weights are downloaded).
RUN curl --fail --location --retry 5 \
        https://codeload.github.com/VAST-AI-Research/UniRig/tar.gz/6793c6640ff01c8fb389f3993434124bb43d2933 \
        --output /tmp/unirig.tar.gz \
    && echo "ebdda5907b520b6ccfa0524f5050c7141475d203289052e9c39024fae039c1a1  /tmp/unirig.tar.gz" | sha256sum --check --strict \
    && mkdir -p /opt/unirig/models/opt-350m \
    && tar --extract --gzip --file /tmp/unirig.tar.gz --strip-components=1 --directory /opt/unirig \
    && rm /tmp/unirig.tar.gz \
    && curl --fail --location --retry 5 \
        https://huggingface.co/facebook/opt-350m/resolve/08ab08cc4b72ff5593870b5d527cf4230323703c/config.json \
        --output /opt/unirig/models/opt-350m/config.json \
    && echo "3ec75df0e166476e342cf95226ba775d8155449a7b1e430728b3ca26b425e4ab  /opt/unirig/models/opt-350m/config.json" | sha256sum --check --strict

COPY run.py glb_validation.py /opt/vonk/source/

# Build-time import, SubMConv3d equivalence, and weights_only checkpoint unpickling smoke
# (no GPU, no weights): verifies both UniRig stages import cleanly with run.py's shims,
# SubMConv3d matches dense Conv3d with KRSC weights, and both checkpoints' safe_globals
# allowlists unpickle their observed non-torch globals with weights_only=True.
RUN python3 -c "import torch, transformers, einops, omegaconf, box, addict, timm, yaml, scipy, trimesh, pygltflib; from vonk_agent_protocol.job_inputs import RecipeJobInputManifest" \
    && python3 -c "import sys; sys.path[:0] = ['/opt/vonk/source', '/opt/unirig']; import run; run.install_all_shims(); from src.model.unirig_ar import UniRigAR; from src.model.unirig_skin import UniRigSkin; from src.tokenizer.parse import get_tokenizer; from src.data.raw_data import RawSkeleton" \
    && python3 -c "import sys, torch, torch.nn as nn; sys.path.insert(0, '/opt/vonk/source'); import run; run.install_spconv_shim(); import spconv.pytorch as spconv; torch.manual_seed(0); grid = torch.randn(1, 3, 7, 7, 7); mask = (torch.rand(7, 7, 7) > 0.6); grid = grid * mask; dense = nn.Conv3d(3, 5, kernel_size=3, padding=1, bias=True); subm = spconv.SubMConv3d(3, 5, kernel_size=3, bias=True); subm.weight.data.copy_(dense.weight.data.permute(0, 2, 3, 4, 1).contiguous()); subm.bias.data.copy_(dense.bias.data); coords = mask.nonzero(as_tuple=False); idx = torch.cat([torch.zeros(len(coords), 1, dtype=torch.int32), coords.int()], dim=1); feat = grid[0, :, coords[:, 0], coords[:, 1], coords[:, 2]].T.contiguous(); st = spconv.SparseConvTensor(feat, idx, [7, 7, 7], 1); out_s = subm(st).features; out_d = dense(grid)[0, :, coords[:, 0], coords[:, 1], coords[:, 2]].T; assert torch.allclose(out_s, out_d, atol=1e-5), (out_s - out_d).abs().max()" \
    && python3 -c "import collections, io, sys, torch; sys.path.insert(0, '/opt/vonk/source'); import run; buf = io.BytesIO(); torch.save({'state_dict': OrderedDict({'w': torch.zeros(1)}) if (OrderedDict := collections.OrderedDict) else {}}, buf); buf.seek(0); ctx = torch.serialization.safe_globals(run._skeleton_checkpoint_globals()); ctx.__enter__(); out = torch.load(buf, map_location='cpu', weights_only=True); ctx.__exit__(None, None, None); assert 'w' in out['state_dict']" \
    && python3 -c "import collections, io, sys, torch; from box import Box; sys.path.insert(0, '/opt/vonk/source'); import run; buf = io.BytesIO(); torch.save({'state_dict': collections.OrderedDict({'w': torch.zeros(1)}), 'loss_config': Box({'vertex_loss': 1.0})}, buf); buf.seek(0); ctx = torch.serialization.safe_globals(run._skin_checkpoint_globals()); ctx.__enter__(); out = torch.load(buf, map_location='cpu', weights_only=True); ctx.__exit__(None, None, None); assert out['loss_config']['vertex_loss'] == 1.0" \
    && python3 -c "import pathlib, sys, tempfile, numpy as np, trimesh; sys.path.insert(0, '/opt/vonk/source'); import run; from glb_validation import normalize_glb_json_padding, validate_mesh_glb; box = trimesh.creation.box(extents=(1.0, 1.0, 1.0)); v = np.asarray(box.vertices, dtype=np.float32); vn = np.asarray(box.vertex_normals, dtype=np.float32); f = np.asarray(box.faces, dtype=np.int64); j = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=np.float32); p = np.array([-1, 0], dtype=np.int64); w = np.full((len(v), 2), 0.5, dtype=np.float32); d = pathlib.Path(tempfile.mkdtemp()); out = d / 'smoke.glb'; run.export_rigged_glb(v, vn, f, ['root', 'spine'], j, p, w, out); normalize_glb_json_padding(out); validate_mesh_glb(out, profile='skinned')" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown 10001:10001 /outputs

USER 10001:10001
WORKDIR /opt/unirig
ENTRYPOINT []
