FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT"

# atakann's images/diffusers: diffusers 0.41.0 and transformers 5.19.0 on NVIDIA's PyTorch 26.07 for the
# GB10 (pinned by its arm64 digest), installed with NGC's PIP_CONSTRAINT off as the kit does. The kit lets pip
# resolve the rest (accelerate unpinned); here requirements.lock holds that resolution with hashes, as of the
# creator's measurement (2026-10-12, so accelerate 1.15.0), without NGC's own torch, numpy and CUDA packages
# and without what the base already has at versions the kit's pip keeps: the build log's already-satisfied and
# found-existing packages, Pygments and PyYAML (Ubuntu's, via llvm-18-tools, no pip RECORD to replace) and the
# packages only those depend on. typing-inspection stays: the base's 0.4.2 is older than pydantic needs.
# The build fails if pip replaced NVIDIA's torch. No weights inside. We add the Vonk job runner, the job-input
# contract and the runtime user.
COPY requirements.lock /opt/vonk/requirements.lock
RUN PIP_CONSTRAINT= pip install --no-cache-dir --no-deps --require-hashes -r /opt/vonk/requirements.lock
RUN python -c "import torch; assert 'nv26.07' in torch.__version__, torch.__version__"
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN PIP_CONSTRAINT= python3 -m pip install --no-cache-dir --no-deps /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && python3 -c "from diffusers import QwenImage21Pipeline" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
COPY job.py /opt/vonk/job.py
COPY --chmod=0755 launcher /opt/vonk/bin/pytorch-pipeline
ENV HOME=/state
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
