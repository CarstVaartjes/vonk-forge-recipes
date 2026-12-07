FROM docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:2396393dc8a031a6faf810894ec8e40c8d80e2a1177cfda0c2bf81acac9aa240

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's images/fastvideo: FastVideo at the commit the kit pins, following its DGX Spark install guide
# (uv, CUDA 13, fastvideo-kernel built for sm_121) on the CUDA 13.0.3 devel image the kit names (pinned by
# its arm64 digest). The kit clones FastVideo with git and checks out the commit with the two kernel
# submodules, as here. The kit installs whatever uv astral.sh serves; this image takes uv 0.13.1, the
# digest-checked release the kit's nemotron-transcribe image pins. The kit's `uv pip install -e .` resolves
# FastVideo's dependencies at build time; here they come from requirements.lock with --require-hashes
# (generated from requirements.in by the command in its header), the source-only ones from
# requirements-sdist.txt, then fastvideo-kernel (built from the checkout, as the project's aarch64 uv source
# does) and FastVideo itself, both --no-deps --no-build-isolation. No weights inside. We add the Vonk job
# runner, the job-input contract and the runtime user.
ARG UV_RELEASE=0.13.1
ARG UV_SHA256=9041c73c99fdc5892cf128140beb354eca9231d502068cc36e6cb53a8e59ad14
RUN apt-get update && apt-get install -y --no-install-recommends git curl ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sfL -o /tmp/uv.tgz \
      https://github.com/astral-sh/uv/releases/download/${UV_RELEASE}/uv-aarch64-unknown-linux-gnu.tar.gz \
    && echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tgz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tgz
ARG FASTVIDEO_SHA=d4f144581d6882d5bceb288ca13d767c054ca041
RUN git clone https://github.com/hao-ai-lab/FastVideo.git /opt/FastVideo \
    && cd /opt/FastVideo && git checkout "$FASTVIDEO_SHA" \
    && git submodule update --init --recursive fastvideo-kernel/include/cutlass fastvideo-kernel/include/tk
WORKDIR /opt/FastVideo
ENV VIRTUAL_ENV=/opt/FastVideo/.venv PATH=/opt/FastVideo/.venv/bin:$PATH
RUN UV_PYTHON_INSTALL_DIR=/opt/python uv venv .venv --python 3.12 --python-preference only-managed --seed
COPY requirements.lock requirements-sdist.txt /opt/vonk/build/
# no GPU during the build, so name the arch and the torch backend (the guide's CI/Docker path)
# MAX_JOBS: the kernel build runs parallel nvcc jobs that can fill the 128 GB
RUN UV_TORCH_BACKEND=cu130 uv pip install --require-hashes --no-deps -r /opt/vonk/build/requirements.lock \
    && uv pip install --require-hashes --no-deps --no-build-isolation -r /opt/vonk/build/requirements-sdist.txt \
    && MAX_JOBS=4 TORCH_CUDA_ARCH_LIST=12.1a uv pip install --no-deps --no-build-isolation ./fastvideo-kernel \
    && uv pip install --no-deps --no-build-isolation -e . \
    && rm -rf /opt/vonk/build
RUN python -c "import torch; print(torch.__version__, torch.version.cuda)"
# Build-time sm_121 kernel scan (scan-sm121.py): fastvideo-kernel's compiled ops, which FastVideo's FP4 attention
# needs, must carry a loadable image; the FP4 attention and quantization modules are scanned when built. Not
# covered: torch's and FlashInfer's own kernels, as their wheels publish them, and Triton/FlashInfer JIT kernels.
COPY scan-sm121.py /opt/scan-sm121.py
RUN set -eux; \
    SP=/opt/FastVideo/.venv/lib/python3.12/site-packages; \
    python /opt/scan-sm121.py --require "$(ls "$SP"/fastvideo_kernel/_C/fastvideo_kernel_ops*.so)" \
      $(ls "$SP"/fp4attn_cuda*.so "$SP"/fp4quant_cuda*.so 2>/dev/null || true); \
    rm /opt/scan-sm121.py
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN uv pip install --no-deps /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && python -c "import vonk_agent_protocol.job_inputs, yaml" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
COPY job.py /opt/vonk/job.py
COPY --chmod=0755 launcher /opt/vonk/bin/pytorch-pipeline
ENV HOME=/state FLASHINFER_WORKSPACE_BASE=/state/flashinfer
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
