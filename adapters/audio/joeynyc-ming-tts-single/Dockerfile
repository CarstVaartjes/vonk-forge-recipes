FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3

LABEL org.opencontainers.image.source="https://github.com/joeynyc/spark-voice" \
      org.opencontainers.image.revision="287cecbf44a9c036de905acaa2fc3bde73e37808" \
      org.opencontainers.image.licenses="MIT"

# joeynyc's engines/ming-tts: Ming 3.0 TTS (0.5B) on NVIDIA's PyTorch 26.07 for the GB10 (pinned by its arm64 digest).
# The kit's pip line (requirements.in: transformers 4.46.3, accelerate 1.3.0, x_transformers 2.9.2, diffusers 0.33.0 and
# five unpinned packages) is held here as requirements.lock with hashes, resolved as of the kit's release (2026-11-01),
# without NGC's own torch, numpy and CUDA packages and what the base already has. The kit relies on NGC's PIP_CONSTRAINT
# to keep NVIDIA's torch; here the constraint is off and the build fails if pip replaced it. The kit also removes torchao
# (transformers 4.46 / diffusers 0.33 break on NGC's newer torchao at import; Ming doesn't use it).
COPY requirements.lock /opt/vonk/requirements.lock
RUN PIP_CONSTRAINT= pip install --no-cache-dir --no-deps --require-hashes -r /opt/vonk/requirements.lock \
 && pip uninstall -y torchao
RUN python3 -c "import torch; assert 'nv26.07' in torch.__version__, torch.__version__"
# inclusionAI's inference code (MIT), pinned by the kit; the weights are the pinned Model mounted at /models.
ARG MING_TTS_COMMIT=028c1eace193e7acdb256453da89b6e9207e052b
RUN git clone -q https://github.com/inclusionAI/Ming-3.0-tts /opt/ming-tts \
 && git -C /opt/ming-tts checkout -q ${MING_TTS_COMMIT} && rm -rf /opt/ming-tts/.git
# torchaudio has no aarch64 CUDA wheel that matches NGC torch; Ming only needs two small pieces of it.
COPY shim /opt/shim
COPY server.py /opt/server.py
ENV PYTHONPATH=/opt/shim:/opt/ming-tts \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/state
# Build-time import smoke (no GPU, no weights): the shim and the code the server imports.
RUN python3 -c "import torchaudio, tts_tasks, ming_tts, fastapi, uvicorn, onnxruntime, soundfile"
COPY --chmod=0755 pytorch-server /opt/vonk/bin/pytorch-server
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state
WORKDIR /opt
USER 10001:10001
ENTRYPOINT []
