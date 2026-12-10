FROM docker.io/lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf

LABEL org.opencontainers.image.source="https://github.com/Alssndr0/qwen4-35b-a3b-spark-sglang" \
      org.opencontainers.image.revision="18a3494469fa98584971c126ae1e184652356c87" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

# Alssndr0's kit (work in progress) runs SGLang's Qwen4 day-0 image
# (lmsysorg/sglang:qwen4-arm64-ee7b5f2, pinned by arm64 digest in run.sh) with 27 changed SGLang files
# and two data files mounted read-only over it. We pin the same image digest and bake the same files in
# at the same paths: files/sglang/<path> replaces <path> under /sgl-workspace/sglang/python/sglang/,
# the draft vocabulary lands at /draftvocab and the verify-cutoff predictor at /vl3, where the kit's
# environment switches (set by the recipe) point. We add the Vonk launcher and the runtime user.
COPY files/sglang/ /sgl-workspace/sglang/python/sglang/
COPY files/data/hot49152_mix.pt /draftvocab/hot49152_mix.pt
COPY files/data/vl3_models.pt /vl3/vl3_models.pt
COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

USER 10001:10001
ENTRYPOINT []
