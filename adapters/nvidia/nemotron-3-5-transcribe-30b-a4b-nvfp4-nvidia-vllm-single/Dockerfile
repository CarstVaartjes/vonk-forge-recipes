FROM vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e

LABEL org.opencontainers.image.source="https://github.com/NVIDIA-NeMo/Speech" \
      org.opencontainers.image.revision="a3d9fe81e807d81735f06be92351cc010daf10dc" \
      org.opencontainers.image.version="vllm 0.33.0" \
      io.vonk.source-archive-sha256="d983d5a31ef58764a8bd7b483e1ed9af91b1dea5767e01cec8069d808e785a6b" \
      io.vonk.upstream-image="vllm/vllm-openai:v0.33.0 (named by NeMo Speech main a12deb91: pyproject vllm==0.33.0, docs/source/speechlm2/nemotron_transcribe.rst)"

COPY --chmod=0755 vllm /opt/vonk/bin/vllm
COPY verify-runtime.py /opt/vonk/verify-runtime.py
# The model card installs NeMo Speech with `uv sync --extra asr --extra vllm` and adds
# av==19.0.2. The immutable vLLM 0.33.0 base already supplies the Torch and vLLM stack,
# so only the packages it lacks are installed, at the versions NeMo's uv.lock pins.
COPY requirements-nemo.lock /opt/vonk/requirements-nemo.lock
RUN pip install --no-cache-dir --no-deps --require-hashes -r /opt/vonk/requirements-nemo.lock
# NeMo Speech main, pinned by commit and archive digest; it provides the nemo_speechlm vLLM plugin.
RUN curl -fsSL -o /tmp/nemo-speech.tar.gz https://codeload.github.com/NVIDIA-NeMo/Speech/tar.gz/a3d9fe81e807d81735f06be92351cc010daf10dc \
    && echo "d983d5a31ef58764a8bd7b483e1ed9af91b1dea5767e01cec8069d808e785a6b  /tmp/nemo-speech.tar.gz" | sha256sum --check --strict - \
    && mkdir /tmp/nemo-speech \
    && tar -xzf /tmp/nemo-speech.tar.gz -C /tmp/nemo-speech --strip-components=1 \
    && pip install --no-cache-dir --no-deps /tmp/nemo-speech \
    && rm -rf /tmp/nemo-speech /tmp/nemo-speech.tar.gz \
    && python3 /opt/vonk/verify-runtime.py

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
