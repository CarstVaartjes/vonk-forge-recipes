FROM docker.io/vllm/vllm-openai@sha256:6ff5ff0ddf3658d2c2d677dac5ca2d4726ce0156b4371166d918181b210bd4bc

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's images/vllm-ernie: the official vLLM image (commit 5df63a7, linux/arm64, pinned by digest)
# plus Baidu's vLLM-ERNIE plugin at the commit the kit pins, with one file of the kit's changed so the
# model starts on compute capability 12 (attention.py: HCA layers on vLLM's
# DeepseekV4FlashInferSM120Attention, DSA layers on a FlashInfer SM120 sparse MLA impl that passes the
# per-head attention sink; the plugin's FLASHMLA_SPARSE path has no sm_12x build). The kit ADDs the
# plugin's Git repository; this image takes the same commit as a digest-checked codeload archive and
# installs it with --no-deps as the kit does. It is built with --no-build-isolation from the image's own
# setuptools (vLLM 5df63a7 requires setuptools>=78.1.1, the plugin's backend needs >=77.0.3; a build
# check fails if it is older), so the build fetches nothing from PyPI. We add the Controller rendezvous
# launcher with its peer watchdog and the runtime user.
ARG ERNIE_COMMIT=ba322a5634f91d3e6f96ae711df72ddaf3c38b6e
ARG ERNIE_ARCHIVE_SHA256=b841096a281288b2a09f56bc3ed021ce05667acbd1b7f8ec0682019ca0cd9841
RUN mkdir -p /opt/vllm-ernie \
    && curl -fsSL "https://codeload.github.com/baidu/vLLM-ERNIE/tar.gz/${ERNIE_COMMIT}" -o /tmp/vllm-ernie.tar.gz \
    && echo "${ERNIE_ARCHIVE_SHA256}  /tmp/vllm-ernie.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/vllm-ernie.tar.gz --strip-components=1 -C /opt/vllm-ernie \
    && rm /tmp/vllm-ernie.tar.gz \
    && python3 -c "import setuptools, sys; sys.exit(tuple(map(int, setuptools.__version__.split('.')[:2])) < (77, 0))" \
    && pip install --no-deps --no-build-isolation --no-cache-dir /opt/vllm-ernie \
    && python3 -c "import vllm, vllm_ernie; print(vllm.__version__)"
COPY images/vllm-ernie/attention.py /usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/attention.py
COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY verify-runtime.py /opt/vonk/build/

RUN python3 -m compileall -q /usr/local/lib/python3.12/dist-packages/vllm_ernie/models/ernie5_5/nvidia/attention.py \
    && python3 /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

ENV CUTE_DSL_ARCH=sm_121a \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

USER 10001:10001
ENTRYPOINT []
