FROM docker.io/vllm/vllm-openai@sha256:3fa8ee935b2797c7268ad98b35cb5a90298dd3a8bfcc73928a982014fe223140

LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark" \
      org.opencontainers.image.revision="8716dadcf5fdba35ac9b812168a957b29f14e734" \
      org.opencontainers.image.licenses="Apache-2.0"

# tonyd2wild's kit runs vLLM's nightly image (nightly-bbeefbde4d0914d96e92674cce4458e0bcce4b22,
# pinned here by the digest of its arm64 manifest) and bind-mounts four files over the image's copies: the model file of
# vLLM PR #75696 and its own prompt_logprob, kv_cache_planning and adaptive_verification. We copy them in at build time
# instead. Our own sha256 check of each stock file (the image's copy at that nightly; for the last three, the overlay with
# the kit's own diff taken out) runs before, and one of each overlay file after. The vLLM tree is Python 3.14.
COPY overlays /opt/vonk/build/overlays
COPY cap-vllm-media.py /tmp/cap-vllm-media.py
COPY LICENSE.upstream /opt/vonk/licenses/tonyd2wild/LICENSE
COPY NOTICE.upstream /opt/vonk/licenses/tonyd2wild/NOTICE
COPY vonk-muse-glimmer-1-5-chat-template.jinja /opt/vonk/muse-glimmer-1-5-chat-template.jinja

RUN set -e; \
    V=/usr/local/lib/python3.14/dist-packages/vllm; \
    overlay() { \
      F="$V/$1/$2"; \
      echo "$3  $F" | sha256sum -c -; \
      cp "/opt/vonk/build/overlays/$2" "$F"; \
      echo "$4  $F" | sha256sum -c -; \
      chmod a+r "$F"; \
    }; \
    overlay model_executor/models muse_glimmer.py c1b088701c45a1cc8ef488b6ba8ecabdabe26b91df8d81d963dca0d452097a37 011a7fa301754b0cea34303bbaa6b7f8db51ff57fb0347f6845646f2f650d963; \
    overlay v1/worker/gpu/sample prompt_logprob.py 7f53c4f1422a47519cdf3c9a94bece30be5e3db1849605cabe229108ce712883 c9c2856ec7498cfb90de437bba0774ff265fc4461b7b439eff0abc8938c5632b; \
    overlay v1/core kv_cache_planning.py ddeed87450a928665d3b04dca5d8787287af577a39be69152c4aa876cdd91a6e 810fa4feda41b0e8ad17be2021d097d6255588ccd1c2e216df46c0ef74adcf09; \
    overlay v1/worker/gpu/spec_decode adaptive_verification.py 5d9ae3ac59806fa8d5f36b1493fcac61e3b765e847aa752fccae405c3e132e54 f4b9f4632b095d65d688c98c8527cd50720734d7508bfa1bd3d5b634fcd8e5f3; \
    rm -rf /opt/vonk/build; \
    chmod -R a+rX /opt/vonk/licenses; \
    install --directory --mode=0755 /opt/vonk/bin; \
    printf '%s\n' '#!/bin/sh' 'exec vllm "$@"' > /opt/vonk/bin/vllm; \
    chmod 0755 /opt/vonk/bin/vllm
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

USER 10001:10001
ENTRYPOINT []
