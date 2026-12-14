# Jay Leaton's GLM-5.3-Flash two-Spark TensorFold kit (jayleaton/glm53-tensorfold-spark, Apache-2.0): TensorFold 0.3.4 (Python
# package, MIT) at the kit's submodule commit 2f8e514b plus the kit's 85 engine patches (patches/0001-0700, applied in filename
# order as the kit's docker/Dockerfile does with PATCHES empty), on NVIDIA's PyTorch container 26.07 (arm64). The creator publishes
# no image (scripts/serve.sh build builds glm53-tensorfold:dev on each node), so this is the kit's own docker/Dockerfile with the
# Controller's static source policy applied: the digest-pinned base, the submodule commit fetched as its codeload archive and
# checked by SHA-256 (the kit takes it from the git submodule), and the kit's own steps otherwise unchanged: libibverbs check,
# xgrammar 0.2.8 with --no-deps then transformers 5.17.0 with the torch-unchanged assertion, patches, pip install of the tree.
# TensorFold is Python here: the engine's CUDA kernels JIT-compile on the GB10 at first start into the platform's cache
# (TORCH_EXTENSIONS_DIR, TRITON_CACHE_DIR, CUDA_CACHE_PATH), so no CPU or GPU target is baked into the image and nothing
# depends on the machine that builds it. The kit's docker/entrypoint.sh is kept as a creator copy; tensorfold-serve maps the
# Controller's placement onto the variables it reads and runs it.
FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3
LABEL org.opencontainers.image.source="https://github.com/jayleaton/glm53-tensorfold-spark" \
      org.opencontainers.image.revision="1b4fb60929b1e0a6e498e5478a3bf6b3d1b27b58" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT" \
      io.vonk.source-archive-sha256="ec098cd28e09030d7899e8da15a4ff3e9d7bc4119e51fec37db9f18fe74b960c" \
      ai.vonkforge.runtime-interface="v1"
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

# patches/0230 (GLM53_TF_COMM_BACKEND=roce) builds its RDMA proxy against libibverbs at first use. The 26.07 base already ships
# libibverbs-dev + ibverbs-providers; install them only if a base ever drops them (the kit's own test).
RUN test -f /usr/include/infiniband/verbs.h || (apt-get update \
 && apt-get install -y --no-install-recommends libibverbs-dev ibverbs-providers && rm -rf /var/lib/apt/lists/*)

# patches/0610 (structured output): xgrammar 0.2.8 goes in with --no-deps, then transformers 5.17.0; the build fails if torch changed
# (the base's torch is a pre-release pip cannot match to xgrammar's `torch>=1.10`), exactly as the kit's Dockerfile does.
RUN python -c "import torch; print(torch.__version__)" > /tmp/torch-before.txt \
 && pip install --no-deps "xgrammar==0.2.8" \
 && pip install "transformers==5.17.0" \
 && python -c "import torch, xgrammar, transformers, importlib.metadata as m; \
v = open('/tmp/torch-before.txt').read().strip(); assert torch.__version__ == v, (torch.__version__, v); \
print('xgrammar', m.version('xgrammar'), 'transformers', transformers.__version__, 'torch', torch.__version__, '(unchanged)')" \
 && rm /tmp/torch-before.txt

# TensorFold at the kit's submodule commit, then every kit patch in order.
COPY patches /src/patches
RUN curl -fsSL --retry 3 -o /tmp/tensorfold.tar.gz https://codeload.github.com/ashhart/TensorFold/tar.gz/2f8e514b0b7d615df7c971627ce3c0fb7e55d93a \
 && echo "ec098cd28e09030d7899e8da15a4ff3e9d7bc4119e51fec37db9f18fe74b960c  /tmp/tensorfold.tar.gz" | sha256sum -c - \
 && mkdir /src/TensorFold \
 && tar -xzf /tmp/tensorfold.tar.gz --strip-components=1 -C /src/TensorFold \
 && rm /tmp/tensorfold.tar.gz
RUN cd /src/TensorFold \
 && for p in $(ls /src/patches/*.patch | sort); do \
      echo "applying $p"; git apply --verbose "$p" || patch -p1 --forward < "$p" || exit 1; done \
 && pip install --no-deps /src/TensorFold \
 && pip install "huggingface-hub>=0.24" "tokenizers>=0.20" "safetensors>=0.4" "jinja2>=3.1" \
 && python -c "import tensorfold, torch, triton; print('tensorfold', tensorfold.__file__, 'torch', torch.__version__, 'triton', triton.__version__)" \
 && mkdir -p /opt/vonk/licenses/tensorfold \
 && cp -r LICENSE THIRD_PARTY_NOTICES.md LICENSES /opt/vonk/licenses/tensorfold/ \
 && rm -rf /src

COPY licenses /opt/vonk/licenses
COPY --chmod=0755 entrypoint.sh /opt/vonk/kit/entrypoint.sh
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The kit's caches live in its /cache volume; here they are the platform's writable /outputs/cache, so a restart reuses them
# (torch extensions, Triton kernels, the driver's PTX JIT cache at the kit's 4 GiB).
ENV TENSORFOLD_NO_UPDATE_CHECK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home XDG_CACHE_HOME=/outputs/cache \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    CUDA_CACHE_PATH=/outputs/cache/nv/ComputeCache CUDA_CACHE_MAXSIZE=4294967296 \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
