# KindlingAI's DeepSeek-V4.1-Flash-1214 native recipe for four DGX Sparks (kindlingai/recipes at commit 56651395, MIT, the directory
# https://github.com/kindlingai/recipes/tree/5665139563d4649abb2728e7bedcebac54611768/deepseek-v4.1-flash-1214/dgx-spark/4x/native-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on DeepSeek's official native MXFP4/FP8 weights
# (deepseek-ai/DeepSeek-V4.1-Flash-1214, no requantisation), tensor-parallel over four Sparks (--moe tp --sums arx
# --sum-wire fp8) with the built-in 3-layer MTP draft, NVFP4 KV, prefix reuse and guided decoding. The kit needs tesserax
# 0.8.13 or newer (its kindling.json; the creator measured on the official v0.8.13), so this pins tessera's v0.8.14
# release image ghcr.io/kindlingai/tessera, which satisfies that floor. The kit names no image (its README installs
# tessera with install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte for byte, at the path the
# placement wrapper reads (/opt/vonk/tessera/examples/recipes/<its name>), the wrapper at the platform's launcher path
# (the copy that also takes the KV pool as an argument: adapters/_shared/8974542d-tessera-serve; the kit's generated
# recipe.toml sets a 262,208-token pool and 1 slot, which the creator's measured setup is not, so the recipe passes the
# measured 9,124,096-token pool), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:a619948dce6bda4104242ea00996fd61eebf4aabfd027bbb6c66564dbde15c01

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="5665139563d4649abb2728e7bedcebac54611768" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY deepseek-v4.1-flash-1214/dgx-spark/4x/native-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/deepseek-v4-1-flash-1214-gb10x4/recipe.toml
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models mount.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
