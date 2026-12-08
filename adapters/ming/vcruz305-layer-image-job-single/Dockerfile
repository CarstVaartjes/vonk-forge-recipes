FROM docker.io/vllm/vllm-openai@sha256:6ff5ff0ddf3658d2c2d677dac5ca2d4726ce0156b4371166d918181b210bd4bc

LABEL org.opencontainers.image.source="https://github.com/vcruz305/ming-layer-studio" \
      org.opencontainers.image.revision="6019d918ed798672d9967df6635d80dbdf6e9ace" \
      org.opencontainers.image.licenses="MIT"

# vcruz305's Ming Layer Studio runs Ming-Image's unchanged infer.py on the image atakann's images/ming-image
# builds: vLLM 0.32.0's arm64 image (pinned by digest), only for its torch with sm_121
# kernels; Ming-Image's code at the commit that image pins (d5615110, which has layer-decompose) (here a digest-checked codeload archive) and the
# packages its requirements.txt pins, at the kit's versions (torch and transformer-engine left out, the
# image's torch stays), installed from requirements.lock with --require-hashes (generated from
# requirements.in by the command in its header; torch's own stack is the image's). No weights inside. We add the Vonk job runner, the job-input contract and the
# runtime user.
ARG MING=d5615110e3ae7d27f270eafe5556d669b2069971
ARG MING_ARCHIVE_SHA256=3581784e3c7bf6288c9c171abd08c4acf9c699af46ebc907783484d83a99af40
RUN mkdir -p /opt/ming \
    && curl -fsSL "https://codeload.github.com/inclusionAI/Ming-Image/tar.gz/${MING}" -o /tmp/ming.tar.gz \
    && echo "${MING_ARCHIVE_SHA256}  /tmp/ming.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/ming.tar.gz --strip-components=1 -C /opt/ming \
    && rm /tmp/ming.tar.gz
COPY requirements.lock /opt/vonk/build/requirements.lock
RUN pip install --no-cache-dir --require-hashes --no-deps --only-binary=:all: -r /opt/vonk/build/requirements.lock \
 && rm -rf /opt/vonk/build \
 && python3 -c "import torch, transformers, diffusers, accelerate, peft; print(torch.__version__, transformers.__version__, diffusers.__version__)"
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN python3 -m pip install --no-cache-dir /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && python3 -c "import sys; sys.path.insert(0, '/opt/ming'); import infer, inference_profile" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
COPY job.py /opt/vonk/job.py
COPY --chmod=0755 launcher /opt/vonk/bin/pytorch-pipeline
ENV HOME=/state HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
