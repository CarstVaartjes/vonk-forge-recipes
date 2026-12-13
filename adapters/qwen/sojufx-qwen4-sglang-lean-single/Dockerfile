FROM docker.io/lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf

LABEL org.opencontainers.image.source="https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe" \
      org.opencontainers.image.revision="c0c1b6015ba013240f8fdf4e3228e567feb7f4f6" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

# sojufx's start.sh (PROFILE=lean, the creator's own checkpoint with the fastest profile) runs SGLang's Qwen4 day-0 image
# (lmsysorg/sglang, pinned by its linux/arm64 digest) and, on every start, (1) runs scripts/sglang_image_fix.py, which drops
# the literal "<image>" text alias from the image's Qwen VL processor, (2) mounts every file under patches/sglang/ over
# the same path of the image's SGLang tree, (3) mounts the hot-token list and the verify-cutoff predictor at /opt/qwen-alss,
# and (4) copies tuning/flashinfer-autotune-gb10.json into SGLang's cache as its kernel-tactic seed. We pin the same image
# and bake the same files in at the same paths: the fix once at build time, as root, checked; the patches over the SGLang
# tree; the data at /opt/qwen-alss (the recipe's environment points the creator's switches at it); the tactic seed at
# /opt/vonk/tactics-seed.json, which our launcher copies on every start as start.sh does. The creator's drafter
# conversion (scripts/mx8_draft_convert.py and the scripts/mx8_convert.py it imports) is baked in unchanged and run by
# our launcher on the first start. We add the launcher, the runtime user and a cache home under /outputs/cache.
COPY scripts/sglang_image_fix.py /opt/vonk/build/sglang_image_fix.py
RUN python3 -I /opt/vonk/build/sglang_image_fix.py \
    && rm -rf /opt/vonk/build
COPY patches/sglang/ /sgl-workspace/sglang/
COPY data/hot49152_mix.pt /opt/qwen-alss/hot.pt
COPY data/vl3_models.pt /opt/qwen-alss/vl3.pt
COPY tuning/flashinfer-autotune-gb10.json /opt/vonk/tactics-seed.json
COPY scripts/mx8_convert.py scripts/mx8_draft_convert.py /opt/vonk/convert/
COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

# The creator mounts its cache directory at /root/.cache, so SGLang, FlashInfer and the JIT caches all live under ~/.cache.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/home/.cache

USER 10001:10001
ENTRYPOINT []
