FROM ghcr.io/unitvectory-labs/docker-parakeet-tdt@sha256:8270045c982848de8b5784e1eb71bad3cabf882db6b6be9e0230eafcbee7b74d AS creator

# The creator's linux/arm64 image (docker-parakeet-tdt, built from source revision 176360af, NeMo-Speech.cpp
# caa3f47c, CUDA 13.0.2, sm_121 included) is the one the creator ran end to end on a GB10. It is
# Distroless (no shell), so the platform's launcher is a copy of the same binary: the recipe's
# entrypoint must sit under /opt/vonk/bin, and `nemo-speech serve` takes the platform's --host and
# --port itself. The libraries stay where the image keeps them (LD_LIBRARY_PATH=/opt/nemo/lib).
FROM creator
LABEL org.opencontainers.image.source="https://github.com/UnitVectorY-Labs/docker-parakeet-tdt" \
      org.opencontainers.image.revision="176360af9fe1bef47e50893c6e509a19cfab8baa" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      io.vonk.upstream-image="ghcr.io/unitvectory-labs/docker-parakeet-tdt (linux/arm64, CUDA 13.0.2)"

COPY --from=creator --chmod=0755 /opt/nemo/bin/nemo-speech /opt/vonk/bin/pytorch-server

USER 10001:10001
HEALTHCHECK NONE
ENTRYPOINT []
CMD []
