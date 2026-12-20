# KindlingAI's GLM-5.3 EXLR8 bit387 recipe for four DGX Sparks (kindlingai/recipes at commit a758e64c, MIT, the directory
# https://github.com/kindlingai/recipes/tree/a758e64cd103dfda0718ff049af5cae757e75d32/glm-5.3/dgx-spark/4x/exlr8-tessera)
# runs tesserax, tessera's Rust server, with the creator's recipe.toml on KindlingAI's exlr8 release of GLM-5.3 at its
# bit387 manifest, with KindlingAI's KFly drafter (its target-vocabulary overlay paired by sha256) and KindlingAI's GLM-5.3
# vision tower, tensor-parallel over four Sparks (--moe tp --sums arx --sum-wire fp8). The kit needs tesserax 0.6.12 or
# newer; this pins tessera's v0.8.14 release image ghcr.io/kindlingai/tessera. The kit names no
# image (its README installs tessera with install.sh) and patches nothing. This layer adds the creator's recipe.toml, byte
# for byte, at the path the placement wrapper reads (/opt/vonk/tessera/examples/recipes/glm53-exlr8-gb10x4: the creator's
# name, glm-5.3, has a dot the wrapper refuses), the wrapper at the platform's launcher path (the copy that reads a
# [weights.extra] table, which this kit's recipe.toml uses, and takes the KV pool as an argument: adapters/_shared/8974542d-tessera-serve; the
# kit's generated recipe.toml sets a 262,208-token pool and 1 slot, which the creator's measured setup is not, so the recipe passes the
# measured 163,840-token pool), the licence texts and the non-root user.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:a619948dce6bda4104242ea00996fd61eebf4aabfd027bbb6c66564dbde15c01

LABEL org.opencontainers.image.source="https://github.com/kindlingai/recipes" \
      org.opencontainers.image.revision="a758e64cd103dfda0718ff049af5cae757e75d32" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY glm-5.3/dgx-spark/4x/exlr8-tessera/recipe.toml /opt/vonk/tessera/examples/recipes/glm53-exlr8-gb10x4/recipe.toml
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model, the drafter and the vision tower are used in place from the
# read-only /models mounts (the wrapper links the drafter and the vision tower into tessera's recipes cache, so nothing is
# fetched).
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
