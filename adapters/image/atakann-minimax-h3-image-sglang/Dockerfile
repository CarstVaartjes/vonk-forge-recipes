FROM lmsysorg/sglang@sha256:04c6ebe982a2708585217977b037dcb4a980cf8d26115d019b67c3ffb10d2ad5

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's image/minimax-h3-image-sglang and -mxfp8-sglang run SGLang's nightly image of 2026-11-13 by
# digest, as it ships. No weights inside. We add only the Vonk job runner, the job-input contract and the
# runtime user.
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN python3 -m pip install --no-cache-dir --no-deps /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && python3 -c "import vonk_agent_protocol.job_inputs" \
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
