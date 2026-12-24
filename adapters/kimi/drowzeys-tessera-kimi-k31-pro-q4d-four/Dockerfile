# drowzeys' (keys) Kimi-K3.1-Pro EXLR8 k1 recipe for four DGX Sparks (drowzeys/keys-Kimi-K3.1pro-exlr8-k1.0-both-Mac-DGXspark, MIT, the
# directory https://github.com/drowzeys/keys-Kimi-K3.1pro-exlr8-k1.0-both-Mac-DGXspark/tree/5e3aa98db46e090eda212fb17fb3a5622d7e869f/dgx-spark-4x)
# runs tesserax, tessera's Rust server, on KindlingAI's exlr8 release of Kimi-K3.1-Pro at its k1 manifest with the dense weights
# converted to int4 g32 by the creator's converter, Inferact's DSpark drafter, tensor-parallel over four Sparks (moe tp, arx sums
# on two RoCE lanes, int4 KV, two slots). The creator tuned the kit's recipe on tessera's main branch, ahead of its releases; every
# lowering knob it sets is in tessera's published release image 0.8.14 (the image's own version label), which this pins; the creator's dual-ARX DFlash overlap at two slots needs a tessera newer than the pinned 0.8.14 release; on this image the two slots run without it. The creator's recipe.toml
# is a template (sed fills its placeholders) and its header text is the creator's, kept as published: it is copied byte for byte,
# with the creator's converter, under /opt/vonk/kit/dgx-spark-4x, where the wrapper (adapters/_shared/tessera-q4d-serve, shared)
# reads both. The image has neither a compiler nor Python, so this layer adds g++ (with OpenMP) and python3 for the converter;
# the build compiles and loads a one-line OpenMP library as the converter does, so a missing piece fails here and not on a Spark.
# The same layer adds pip and the hash-locked safetensors and CPU torch (requirements.lock) that drowzeys' apply_o_proj.py
# imports; the abliterated recipe's overlay Model ships that script and the wrapper runs it only when KEYS_O_PROJ_SIDECAR is set.
# The creator's dropper.sh and guard.sh (a page-cache dropper and a memory guard of his own cluster) are left out: the platform
# owns the memory guard. Licence texts and the non-root user are ours.
# Base: the linux/arm64 image ghcr.io/kindlingai/tessera, by digest.
FROM ghcr.io/kindlingai/tessera@sha256:d9f4fb24ba633be50583640e66a1f750162567a5dbe791c97ea8258ba5c8878f

LABEL org.opencontainers.image.source="https://github.com/drowzeys/keys-Kimi-K3.1pro-exlr8-k1.0-both-Mac-DGXspark" \
      org.opencontainers.image.revision="5e3aa98db46e090eda212fb17fb3a5622d7e869f" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

USER 0:0
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1
COPY requirements.lock /tmp/requirements.lock
RUN apt-get update \
    && apt-get install --no-install-recommends --yes g++ python3 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && printf '#include <omp.h>\nextern "C" int threads() { return omp_get_max_threads(); }\n' > /tmp/probe.cpp \
    && g++ -O3 -fopenmp -shared -fPIC /tmp/probe.cpp -o /tmp/libprobe.so \
    && python3 -c "import ctypes; assert ctypes.CDLL('/tmp/libprobe.so').threads() >= 1" \
    && rm /tmp/probe.cpp /tmp/libprobe.so \
    && python3 -m pip install --break-system-packages --no-cache-dir --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cpu --requirement /tmp/requirements.lock \
    && rm /tmp/requirements.lock \
    && python3 -c 'import numpy, safetensors.torch'
COPY licenses /opt/vonk/licenses
COPY dgx-spark-4x/recipe.toml dgx-spark-4x/convert_dense_q8_to_q4.py /opt/vonk/kit/dgx-spark-4x/
COPY --chmod=0755 tessera-q4d-serve /opt/vonk/bin/tessera-serve
RUN test -x /usr/local/bin/tesserax \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# tessera keeps its compiled kernels, costs and checks under ~/.cache/tessera; HOME, TMPDIR (where the converter compiles and
# loads its library) and the kernel cache are under /outputs/cache, the platform's writable state, which also holds the converted
# dense directory. The model and the drafter are used in place from the read-only /models mounts.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TMPDIR=/outputs/cache/tmp \
    TESSERA_KERNEL_CACHE=/outputs/cache/tessera/kernels
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
