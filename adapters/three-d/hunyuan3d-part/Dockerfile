FROM nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962

LABEL org.opencontainers.image.source="https://github.com/Tencent-Hunyuan/Hunyuan3D-Part" \
      org.opencontainers.image.revision="e96be065375438962375b55326416291342958a7" \
      org.opencontainers.image.licenses="LicenseRef-Tencent-Hunyuan-3D-Part-Community-License" \
      io.vonk.adapter="hunyuan3d-part" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

# PYTHONPATH is a platform-owned name, so worker.py places the creator's source trees on sys.path.
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

COPY requirements.lock requirements-sdist.txt /tmp/
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl
# build-essential and python3-dev: Triton JIT needs a compiler and Python.h in every CUDA runtime
# image that pip-installs torch (tests/recipes/test_job_runtime_toolchain.py) and fpsample builds
# from sdist with scikit-build-core/pybind11/cmake. The remaining shared libraries are the
# DT_NEEDED runtime dependencies of pymeshlab 2025.7.post1 (matching adapters/three-d/hunyuan3d-2-1).
RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        build-essential \
        ca-certificates \
        curl \
        libcom-err2 \
        libfontconfig1 \
        libfreetype6 \
        libgl1 \
        libglib2.0-0 \
        libgmp10 \
        libgomp1 \
        libgpg-error0 \
        libharfbuzz0b \
        libice6 \
        libopengl0 \
        libsm6 \
        libx11-6 \
        libx11-xcb1 \
        libxcb1 \
        libxext6 \
        python3 \
        python3-dev \
        python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --requirement /tmp/requirements.lock \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --no-deps --no-build-isolation --require-hashes \
        --requirement /tmp/requirements-sdist.txt \
    && printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/requirements.lock /tmp/requirements-sdist.txt /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

# The creator's source at the pinned commit (only P3-SAM, XPart code/config, LICENSE and NOTICE;
# demo assets, GIFs and example GLBs are omitted).
RUN curl --fail --location --retry 5 \
        https://codeload.github.com/Tencent-Hunyuan/Hunyuan3D-Part/tar.gz/e96be065375438962375b55326416291342958a7 \
        --output /tmp/hunyuan3d-part.tar.gz \
    && echo "882cb34386016d498d2afadeb4dd4a9e5993ad9a77ffc459f278caf3ae58e481  /tmp/hunyuan3d-part.tar.gz" | sha256sum --check --strict \
    && mkdir /tmp/hunyuan3d-part-source \
    && tar --extract --gzip --file /tmp/hunyuan3d-part.tar.gz --strip-components=1 --directory /tmp/hunyuan3d-part-source \
    && install --directory --mode=0755 /opt/hunyuan3d-part /opt/hunyuan3d-part/P3-SAM /opt/hunyuan3d-part/XPart \
    && cp /tmp/hunyuan3d-part-source/LICENSE /tmp/hunyuan3d-part-source/NOTICE /opt/hunyuan3d-part/ \
    && cp /tmp/hunyuan3d-part-source/P3-SAM/model.py /opt/hunyuan3d-part/P3-SAM/ \
    && cp -r /tmp/hunyuan3d-part-source/XPart/partgen /opt/hunyuan3d-part/XPart/ \
    && rm -rf /tmp/hunyuan3d-part.tar.gz /tmp/hunyuan3d-part-source

COPY prepare_upstream.py /tmp/prepare_upstream.py
RUN python3 /tmp/prepare_upstream.py /opt/hunyuan3d-part && rm /tmp/prepare_upstream.py

COPY run.py worker.py sonata_compat.py glb_validation.py /opt/vonk/source/

# Build-time import and pure-PyTorch Sonata/X-Part smoke (no GPU, no weights): verifies SubMConv3d
# matches dense F.conv3d(padding=1) on a 3D grid with KRSC weights, verifies segment_csr across
# sum/mean/min/max, verifies torch_cluster.fps (and attention_blocks.fps) on single and multi-batch
# inputs, imports P3-SAM/X-Part/pymeshlab/fpsample/protocol modules, and verifies P3-SAM constructs
# offline without network access.
RUN python3 -c "\
import sys; \
sys.path[:0] = ['/opt/vonk/source', '/opt/hunyuan3d-part/XPart', '/opt/hunyuan3d-part/P3-SAM']; \
import sonata_compat; sonata_compat.install(); \
import torch, torch.nn.functional as F, fpsample, pymeshlab, spconv.pytorch as spconv, torch_scatter, torch_cluster; \
import numpy as np; \
from model import build_P3SAM; \
from partgen.bbox_estimator.auto_mask_api import AutoMask, YSAM; \
from partgen.models.autoencoders.attention_blocks import fps as attention_fps; \
from partgen.partformer_pipeline import PartFormerPipeline; \
from partgen.models.sonata import load_by_config; \
from vonk_agent_protocol.job_inputs import RecipeJobInputManifest; \
ysam = YSAM(); \
pts = np.random.default_rng(0).uniform(-1, 1, size=(64, 3)).astype(np.float32); \
assert len(fpsample.fps_sampling(pts, 8)) == 8; \
torch.manual_seed(0); \
coords = torch.tensor([[0,0,0,0],[0,0,0,1],[0,0,1,0],[0,1,0,0],[0,1,1,1],[0,2,1,2]], dtype=torch.int32); \
feats = torch.randn(len(coords), 4); \
conv = spconv.SubMConv3d(4, 6, 3, bias=True, indice_key='s'); \
sct = spconv.SparseConvTensor(feats, coords, [4, 4, 4], 1); \
out = conv(sct); assert out.features.shape == (len(coords), 6) and 's' in out.indice_dict; \
dense = torch.zeros(1, 4, 4, 4, 4); \
dense[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]] = feats; \
w_nchw = conv.weight.permute(0, 4, 1, 2, 3).contiguous(); \
ref = F.conv3d(dense, w_nchw, conv.bias, padding=1); \
expected = ref[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]]; \
assert torch.allclose(out.features, expected, atol=1e-5, rtol=1e-5); \
s = torch.tensor([[1.0, 2.0], [3.0, 0.0], [5.0, -1.0]]); ptr = torch.tensor([0, 2, 3]); \
assert torch.allclose(torch_scatter.segment_csr(s, ptr, reduce='sum'), torch.tensor([[4.0, 2.0], [5.0, -1.0]])); \
assert torch.allclose(torch_scatter.segment_csr(s, ptr, reduce='mean'), torch.tensor([[2.0, 1.0], [5.0, -1.0]])); \
assert torch.allclose(torch_scatter.segment_csr(s, ptr, reduce='min'), torch.tensor([[1.0, 0.0], [5.0, -1.0]])); \
assert torch.allclose(torch_scatter.segment_csr(s, ptr, reduce='max'), torch.tensor([[3.0, 2.0], [5.0, -1.0]])); \
fps_src = torch.tensor([[0.0,0.0,0.0],[10.0,0.0,0.0],[5.0,0.0,0.0],[0.0,0.0,0.0],[0.0,10.0,0.0],[0.0,5.0,0.0]]); \
single_idx = torch_cluster.fps(fps_src[:3], ratio=0.5, random_start=False); \
assert single_idx.dtype == torch.long and single_idx.tolist() == [0, 1]; \
batch = torch.tensor([0,0,0,1,1,1], dtype=torch.long); \
multi_idx = attention_fps(fps_src, batch, ratio=0.5, random_start=False); \
assert multi_idx.dtype == torch.long and multi_idx.tolist() == [0, 1, 3, 4]; \
assert torch_cluster.fps(fps_src, None, torch.tensor([0.5, 1.0]), False, None, [0, 3, 6]).tolist() == [0, 1, 3, 4, 5]; \
print('hunyuan3d-part build smoke OK')" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown 10001:10001 /outputs

USER 10001:10001
ENTRYPOINT []
