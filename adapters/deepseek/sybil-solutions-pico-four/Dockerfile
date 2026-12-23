# Sybil Solutions' four-Spark launch of DeepSeek-V4.1-Flash-1214 on the Pico engine (sybil-solutions/local-ai-registry, MIT:
# registry/launches/pico-dgx-ds4-deepseek-v4.1-flash-1214-1024k-4x.json). The launch pins the creator's published image
# ghcr.io/sybil-solutions/pico-dgx-ds4-spark by digest (built by sybil-solutions/local-ai-images, pico-dgx-ds4-spark/): the
# dsgb10 engine of Picom-code/pico-dgx-ds4 (MIT, the commit its pico.upstream.commit label names) with the creator's
# climb1214.patch (label pico.patch.sha256) applied, built for sm_121a with CUDA 13.0 (dsgb10_rank, dsw_convert, engram_pack,
# ring_test), its Rust front end dsfront, the creator's draft-confidence gate cfmlp_1214.bin and the creator's
# /opt/pico/entrypoint.sh, on nvidia/cuda 13.0.2 base (ubuntu24.04). The creator publishes the image, so this runs it as it
# is (nothing of the engine is rebuilt); the kit lock pins its linux/arm64 image by digest.
# Thin layer on top: the Vonk placement wrapper (dsgb10-serve, dsgb10-launch), the start gate, the peer watchdog, the non-root
# user, and the engine's own Engram hash-map writer (engine/engram/py/make_hashmap_stdlib.py of Picom-code/pico-dgx-ds4 at the
# image's engine commit, vendored byte for byte): the engine needs the map (RANK<r>_HASHMAP) and the image does not carry the
# script that the engine's README names for making it.
FROM ghcr.io/sybil-solutions/pico-dgx-ds4-spark@sha256:aa7c21caac12bcd5015cc687e5edb7d09a6f21190ff34744efe635274c2fba4f

LABEL org.opencontainers.image.source="https://github.com/sybil-solutions/local-ai-registry" \
      org.opencontainers.image.revision="79270bea996614bfbc8d05368a62db73a8a8371e" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY --chmod=0755 dsgb10-serve /opt/vonk/bin/dsgb10-serve
COPY --chmod=0755 dsgb10-launch /opt/vonk/bin/dsgb10-launch
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY ds41f-4xgx10-switchless/engine/engram/py/make_hashmap_stdlib.py /opt/vonk/bin/make_hashmap_stdlib.py
# What dsgb10-launch runs from the image: the creator's entrypoint (its rank and front subcommands), the converters, the page
# cache eviction, python3 (3.12, the version make_hashmap_stdlib.py names) and hostname.
RUN test -x /opt/pico/entrypoint.sh \
    && test -x /opt/pico/bin/dsgb10_rank && test -x /opt/pico/bin/dsfront \
    && test -x /opt/pico/bin/dsw_convert && test -x /opt/pico/bin/engram_pack \
    && test -f /opt/pico/tools/evict_cache.py && test -f /opt/pico/cfmlp_1214.bin \
    && test "$(python3 -c 'import sys; print(sys.version_info[:2] == (3, 12))')" = True \
    && command -v hostname > /dev/null \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

ENV HF_HUB_OFFLINE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
