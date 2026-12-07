FROM docker.io/lmsysorg/sglang@sha256:40b02a1d78982c85dda79ade7522b30d8152ee9487d5c075ea7f9134b197d25f

# atakann's images/sglang-ling: SGLang at 20621aa (the nightly the inclusionAI branch ling_v3_support_mxfp4_humming
# is based on), pinned by the linux/arm64 manifest of the index digest the kit's Dockerfile names, plus that branch's
# one commit 079d404: the online FP8 lm_head, the MTP draft sharing that lm_head, and the load fix 20621aa needs for
# Ling-3.0. The three files come from GitHub at the pinned commit and are checked against their sha256, exactly as
# the kit's Dockerfile does. We add the Vonk launcher (two-Spark rendezvous included) and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

ARG C=079d4046003daf757d8a2daa44a3bb8935174b5e
WORKDIR /sgl-workspace/sglang/python/sglang/srt
RUN b=https://raw.githubusercontent.com/inclusionAI/sglang/$C/python/sglang/srt \
 && curl -sfL -o environ.py $b/environ.py \
 && curl -sfL -o models/bailing_moe_v3.py $b/models/bailing_moe_v3.py \
 && curl -sfL -o models/bailing_moe_nextn.py $b/models/bailing_moe_nextn.py \
 && printf '%s\n' "ccce6143c8fdb18cdefb1ab970d3f7d6c38284f094970701860e5d47482a5a05  environ.py" \
    "ac04ef2eaa1e2a736a1daede8189803e568d486119395cf00978479700d54c2d  models/bailing_moe_v3.py" \
    "31c0daeedd3dcb20ac6ef45ba7a065fe603a645f53af6b8a7446b48e8c138af5  models/bailing_moe_nextn.py" \
    | sha256sum -c -
WORKDIR /
ENV SGLANG_ENABLE_FP8_LM_HEAD=1 SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
    SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 SGLANG_ENABLE_JIT_DEEPGEMM=0

COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve

RUN cd /sgl-workspace/sglang/python/sglang/srt \
    && python3 -m py_compile environ.py models/bailing_moe_v3.py models/bailing_moe_nextn.py \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TRITON_CACHE_DIR=/outputs/cache/triton

WORKDIR /state
COPY LICENSE /opt/vonk/LICENSE.dgx-spark-recipes
USER 10001:10001
ENTRYPOINT []
