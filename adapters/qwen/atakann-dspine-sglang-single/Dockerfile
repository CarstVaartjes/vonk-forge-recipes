FROM docker.io/lmsysorg/sglang@sha256:06441be3de19a816ddbac917535e920cbfc7fc43171abc08417394f43634ffb6

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's images/dspine: SGLang 0.5.22 (cu130, linux/arm64, pinned by digest) plus Tencent's DSpine
# plugin at the commit the kit pins, with the kit's gb10.patch for GPUs without FA3 (GB10 is sm_121):
# the draft attention may use triton, ragged verify graphs are skipped when the backend has none, and
# flashinfer's softmax is off in the sampled verify step (it gave NaN rows on the GB10). The kit clones
# the DSpine repository; this image takes the same commit as a digest-checked codeload archive, applies
# the same patch with git apply and installs the plugin editable with --no-deps as the kit does, built
# with --no-build-isolation from the image's own setuptools (the plugin's backend needs >=77; a build
# check fails if it is older), so the build fetches nothing from PyPI. We add the Vonk launcher and the
# runtime user.
ARG DSPINE_COMMIT=0cc92d857a8f7bf252de67995ad4c19251620143
ARG DSPINE_ARCHIVE_SHA256=53e36d984b608dc8973068e31d99165e0a3620ae6b9a72b723d48d39196ff8b2
RUN mkdir -p /opt/dspine \
    && curl -fsSL "https://codeload.github.com/Tencent/DSpine/tar.gz/${DSPINE_COMMIT}" -o /tmp/dspine.tar.gz \
    && echo "${DSPINE_ARCHIVE_SHA256}  /tmp/dspine.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/dspine.tar.gz --strip-components=1 -C /opt/dspine \
    && rm /tmp/dspine.tar.gz
COPY images/dspine/gb10.patch /opt/dspine/
RUN cd /opt/dspine && git apply gb10.patch \
    && python3 -c "import setuptools, sys; sys.exit(tuple(map(int, setuptools.__version__.split('.')[:2])) < (77, 0))" \
    && pip install --no-deps --no-build-isolation -e . \
    && python3 -c "import sglang_dspine.plugin"
COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
