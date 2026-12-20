FROM docker.io/vllm/vllm-openai@sha256:3fa8ee935b2797c7268ad98b35cb5a90298dd3a8bfcc73928a982014fe223140

LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark" \
      org.opencontainers.image.revision="412b038940ea9ae3d2690f935defed7ef4f7a200" \
      org.opencontainers.image.licenses="Apache-2.0"

# tonyd2wild's kit runs vLLM's nightly image (nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22,
# pinned here by the digest of its arm64 manifest) and bind-mounts the model file of vLLM PR #75696
# over the image's copy. We copy it in at build time instead. Our own sha256 check of the stock file
# (the image's copy at that nightly) runs before, and the creator's published sha256 of the overlay
# file runs after. The vLLM tree is Python 3.14.
COPY overlays/muse_glimmer.py /opt/vonk/build/muse_glimmer.py
COPY LICENSE.upstream /opt/vonk/licenses/tonyd2wild/LICENSE
COPY NOTICE.upstream /opt/vonk/licenses/tonyd2wild/NOTICE
COPY vonk-muse-glimmer-1-5-chat-template.jinja /opt/vonk/muse-glimmer-1-5-chat-template.jinja

RUN set -e; \
    F=/usr/local/lib/python3.14/dist-packages/vllm/model_executor/models/muse_glimmer.py; \
    echo "c1b088701c45a1cc8ef488b6ba8ecabdabe26b91df8d81d963dca0d452097a37  $F" | sha256sum -c -; \
    cp /opt/vonk/build/muse_glimmer.py "$F"; \
    echo "011a7fa301754b0cea34303bbaa6b7f8db51ff57fb0347f6845646f2f650d963  $F" | sha256sum -c -; \
    rm -rf /opt/vonk/build; \
    chmod -R a+rX /opt/vonk/licenses "$F"; \
    install --directory --mode=0755 /opt/vonk/bin; \
    printf '%s\n' '#!/bin/sh' 'exec vllm "$@"' > /opt/vonk/bin/vllm; \
    chmod 0755 /opt/vonk/bin/vllm

USER 10001:10001
ENTRYPOINT []
