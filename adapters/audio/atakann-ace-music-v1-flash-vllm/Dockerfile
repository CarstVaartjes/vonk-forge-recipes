FROM docker.io/vllm/vllm-openai@sha256:88e0b17b1e873f6a14b69af9977a8ccf7da3e1ed8910c4f15b74b0cde4c308e4

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="0fae27cfd142ebf47fc62d5278e4ead6221bc86d" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

# atakann's images/acemusic: vLLM's nightly arm64 image, pinned by the digest the kit's Dockerfile names (its torch
# 2.14 with sm_121 kernels and the vLLM the language model runs on), ACE Music's code at the pinned commit installed
# as a package without its dependencies, and the packages ACE Music needs on top of that image at the kit's versions.
# The kit downloads the commit's archive; here its SHA-256 is checked as well. We add the Vonk job runner, the job-input
# contract, the writable cache paths and the runtime user.
ARG ACE=d51f48d9be1702b4ce6c01e91276eb4918281b09
ARG ACE_ARCHIVE_SHA256=1c5b5ef6955254894fed1614954ddd40b31c5fe4216493a92b71f12b8220d44b
RUN mkdir -p /opt/acemusic \
    && curl --fail --silent --show-error --location --retry 5 --output /tmp/acemusic.tar.gz \
        "https://github.com/ACE-Music/ACE-Music-V1-Flash/archive/${ACE}.tar.gz" \
    && echo "${ACE_ARCHIVE_SHA256}  /tmp/acemusic.tar.gz" | sha256sum --check --strict - \
    && tar --extract --gzip --file /tmp/acemusic.tar.gz --directory /opt/acemusic --strip-components=1 \
    && rm /tmp/acemusic.tar.gz
RUN pip install --no-cache-dir scipy==1.18.1 soundfile==0.14.0 tinytag==2.3.2 loguru==0.8.0 py3langid==0.3.0 \
      flash-linear-attention==0.6.0 fla-core==0.6.0 compressed-tensors==0.17.0 \
 && pip install --no-cache-dir --no-deps -e /opt/acemusic

COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN python3 -m pip install --no-cache-dir --no-deps /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

COPY NOTICE /opt/vonk/source/NOTICE
COPY job.py /opt/vonk/source/job.py

# Build-time import smoke (no GPU, no weights): the kit's own check, ACE Music's command line, and the protocol model
# the job reads.
RUN python3 -c "import torch, vllm, acemusic, acemusic.generate; print(torch.__version__, vllm.__version__)" \
    && python3 -c "from vonk_agent_protocol.job_inputs import RecipeJobInputManifest" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/job.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && chown 10001:10001 /outputs

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    XDG_DATA_HOME=/outputs/cache/data \
    HF_HOME=/outputs/cache/huggingface \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer
WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
