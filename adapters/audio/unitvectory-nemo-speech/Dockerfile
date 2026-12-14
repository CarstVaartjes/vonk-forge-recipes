FROM ghcr.io/unitvectory-labs/docker-parakeet-tdt@sha256:967dfba6a585dc591bdd2658d8fd5b992e54b30c500af6aaeb20f96260124454 AS creator

# The creator's linux/arm64 image (docker-parakeet-tdt, the `current` tag its README names, rebuilt weekly:
# source revision a4e73d94, NeMo-Speech.cpp 20999cc, CUDA 13.4.3, sm_121 included). It is
# Distroless (no shell), so the platform's launcher is a copy of the same binary: the recipe's
# entrypoint must sit under /opt/vonk/bin, and `nemo-speech serve` takes the platform's --host and
# --port itself. The libraries stay where the image keeps them (LD_LIBRARY_PATH=/opt/nemo/lib).
FROM ghcr.io/unitvectory-labs/docker-parakeet-tdt@sha256:967dfba6a585dc591bdd2658d8fd5b992e54b30c500af6aaeb20f96260124454
LABEL org.opencontainers.image.source="https://github.com/UnitVectorY-Labs/docker-parakeet-tdt" \
      org.opencontainers.image.revision="a4e73d94569ca6998109c47acd180a4f7fa1d686" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      io.vonk.upstream-image="ghcr.io/unitvectory-labs/docker-parakeet-tdt (linux/arm64, CUDA 13.4.3)"

COPY --from=creator --chmod=0755 /opt/nemo/bin/nemo-speech /opt/vonk/bin/pytorch-server

USER 10001:10001
HEALTHCHECK NONE
ENTRYPOINT []
CMD []
