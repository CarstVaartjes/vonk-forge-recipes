FROM docker.io/lmsysorg/sglang@sha256:bc811ac7ac68c6fca116a49750baca817b8613a30abface8a347682b55d132e3

# NVIDIA local-ai-inference-recipes v0.71: this tier runs the image the kit measured (its performance.yaml
# runtime_revision), pinned by the linux/arm64 manifest; added: the licence, the Vonk launcher, the runtime user and
# our shared Inkling forced-tool-choice patch (adapters/inkling/small-dual), as on knapcio's tier of the same image.
LABEL org.opencontainers.image.source="https://github.com/NVIDIA/local-ai-inference-recipes" \
      org.opencontainers.image.revision="acef2a320c22eb3e1b530e5315253c0dc8932d25"
COPY LICENSE /opt/vonk/LICENSE.upstream
COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve
COPY inkling-forced-tool-grammar.py /opt/vonk/build/inkling-forced-tool-grammar.py
RUN python3 -c "import sglang" \
    && python3 /opt/vonk/build/inkling-forced-tool-grammar.py \
    && rm -rf /opt/vonk/build \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_DISABLE_USAGE_REPORT=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
