FROM docker.io/lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf

LABEL org.opencontainers.image.source="https://github.com/picom-codenv/qwen4-35b-dgx-spark-sglang" \
      org.opencontainers.image.revision="dc9db1e97b090a755868971b3a73b1986a5faaed" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

# picom-codenv's scripts/serve.sh runs SGLang's Qwen4 day-0 image (lmsysorg/sglang:qwen4, an index whose linux/arm64
# manifest is the digest above) with six changed SGLang files mounted read-only over it. We pin the arm64 manifest
# and bake the same files in at the paths serve.sh mounts them. We add the Vonk launcher, which pins the server to the
# performance cores as the creator's --cpuset-cpus does, and the runtime user.
COPY patches/dflash_shortlist.py /sgl-workspace/sglang/python/sglang/srt/models/dflash.py
COPY patches/dflash_worker_v2.py /sgl-workspace/sglang/python/sglang/srt/speculative/dflash_worker_v2.py
COPY patches/qwen3_5.py /sgl-workspace/sglang/python/sglang/srt/models/qwen3_5.py
COPY patches/fp8_utils.py /sgl-workspace/sglang/python/sglang/srt/layers/quantization/fp8_utils.py
COPY patches/hyperconnection.py /sgl-workspace/sglang/python/sglang/srt/layers/hyperconnection.py
COPY patches/qwen4_exp.py /sgl-workspace/sglang/python/sglang/srt/models/qwen4_exp.py
COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve
RUN command -v taskset >/dev/null \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

USER 10001:10001
ENTRYPOINT []
