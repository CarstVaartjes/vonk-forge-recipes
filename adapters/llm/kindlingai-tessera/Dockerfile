# KindlingAI's tessera GB10 recipes (kindlingai/tessera at a release, MIT, examples/recipes/hy4-flash with its gb10x1
# and gb10x2 profiles, and glm53-gb10x4) run tessera's promoted release image as it is: tesserax, the Rust server built
# from that release, on nvidia/cuda 13.0.1 with NVRTC and ibverbs (arm64), kernels compiled at run time for sm_121.
# The kit directories name no image; this pins the release the creator promoted to ghcr.io/kindlingai/tessera:latest
# (its OCI revision label is the release commit, the Kit commit below), which the published-image follow moves.
# The GLM recipe names module = "../glm53-moe/model", a Rust crate that tesserax builds to wasm with cargo when it finds
# a Cargo.toml there; the image has no Rust. The first stage builds that crate from the same commit, as tesserax would
# (cargo build --release --target wasm32-unknown-unknown, here --locked, with the toolchain of the repository's
# rust-toolchain.toml), and the final stage puts the .wasm at that path, where tesserax reads it as the module file. The
# creator's recipe.toml files stay byte-identical. This layer adds only that module, the vendored recipe.toml files, the
# Controller placement wrapper at the platform's launcher path, the licence text and the non-root user.
# Kit: https://github.com/kindlingai/tessera/tree/73a9e2767dc6a840028de129e609edbabe7eb9cc/examples/recipes
# Bases: rust:1.99.1-bookworm and the promoted ghcr.io/kindlingai/tessera release, both the linux/arm64 image by digest.
FROM docker.io/library/rust@sha256:e566673f94ee3013baae79d08125b5ca1e66e9be2db8d4e07f2e4f81b5b99807 AS module
ENV RUSTUP_TOOLCHAIN=1.99.1
RUN test "$(rustc --version | cut -d' ' -f2)" = 1.99.1 && rustup target add wasm32-unknown-unknown \
 && git init -q /src && git -C /src fetch -q --depth 1 https://github.com/kindlingai/tessera.git 73a9e2767dc6a840028de129e609edbabe7eb9cc \
 && git -C /src checkout -q --detach FETCH_HEAD && test "$(git -C /src rev-parse HEAD)" = 73a9e2767dc6a840028de129e609edbabe7eb9cc
WORKDIR /src/examples/recipes/glm53-moe/model
RUN cargo build --locked --release --target wasm32-unknown-unknown --manifest-path Cargo.toml --target-dir /build \
 && test -s /build/wasm32-unknown-unknown/release/tessera_glm53_moe_module.wasm

FROM ghcr.io/kindlingai/tessera@sha256:34c6df96eb3a4783b2a34eb84a2a866c29713e9c8cc8cf6e087634da1dc715ee

LABEL org.opencontainers.image.source="https://github.com/kindlingai/tessera" \
      org.opencontainers.image.revision="73a9e2767dc6a840028de129e609edbabe7eb9cc" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
COPY licenses /opt/vonk/licenses
COPY examples /opt/vonk/tessera/examples
COPY --from=module /build/wasm32-unknown-unknown/release/tessera_glm53_moe_module.wasm /opt/vonk/tessera/examples/recipes/glm53-moe/model
COPY --chmod=0755 tessera-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME and the kernel cache are under
# /outputs/cache, the platform's writable state. The model is used in place from the read-only /models mounts.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
