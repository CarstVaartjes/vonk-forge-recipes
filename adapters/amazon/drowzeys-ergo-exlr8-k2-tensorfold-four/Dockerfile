# drowzeys (keys) keys-DGX-Spark-TP4-Ergo-1.1T-exlr8-K2-K2.5-DSpark-CUDA v1.0.3 at 76e8304b (Apache-2.0), CKPT=k2: Amazon Ergo
# 1.1T on four DGX Sparks (TP=4) from KindlingAI's exlr8 release (main branch, manifest k2: routed experts at 2 bits a
# weight, the shared expert at 4) with Amazon's DSpark draft, served by tf-ergo-cuda, the creator's CUDA rank engine, and
# the kit's OpenAI front end.
# The creator publishes no image or binary for this kit (README: build it), so this is scripts/build.sh for CKPT=k2:
# TensorFold at the kit's BASE (038b7a6a, its codeload archive by SHA-256) with the kit's patches 0001-0003 applied in
# order, built with Zig 0.17.0 and CUDA 13.0's nvcc for sm_121: `zig build tf-ergo-cuda -Doptimize=ReleaseFast
# -Dnvcc=... -Dsm=121 -Dtp-nvcc=...`, plus -Dcpu=baseline (the kit builds on the Spark that runs it; this image is
# built on a hosted arm64 runner and must run on a GB10) and the same build's `fatbins` step for the build-time sm_121
# scan. The patches come from the kit archive at the pinned commit, also by SHA-256. install.sh's NCCL 2.30.4
# (libnccl.so.2 from NVIDIA's nvidia-nccl-cu13 wheel, both SHA-256 pins) and front-end venv (jinja2 and tokenizers;
# huggingface_hub and xxhash only serve the kit's download scripts) are installed as install.sh does, with rdma-core's
# libibverbs and mlx5 provider (the engine's RoCE transport dlopens libibverbs), the placement wrapper, the start gate
# and the non-root user. The driver supplies libcuda.so.1.
FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils python3 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && ln -s /opt/zig/zig /usr/local/bin/zig \
 && test "$(zig version)" = 0.17.0
RUN mkdir -p /src/tensorfold /src/kit \
 && curl -fsSL --retry 3 -o /tmp/tensorfold.tar.gz https://codeload.github.com/ashhart/TensorFold/tar.gz/038b7a6a96ec5ed8de0964ee78aeec52b1c858b0 \
 && echo "b50570e67886a5326f184220dc153ae91291201496966827f7a3a1f5ae5ecbcc  /tmp/tensorfold.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/tensorfold.tar.gz --strip-components=1 -C /src/tensorfold \
 && curl -fsSL --retry 3 -o /tmp/kit.tar.gz https://codeload.github.com/drowzeys/keys-DGX-Spark-TP4-Ergo-1.1T-exlr8-K2-K2.5-DSpark-CUDA/tar.gz/76e8304b3264004ab0944f74547044f0c2d4fc61 \
 && echo "7c9514590a261f1f8bc1d4ba82849c02cea4d34606fdf83a651f1c5a7ab96b21  /tmp/kit.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/kit.tar.gz --strip-components=1 -C /src/kit \
 && rm /tmp/tensorfold.tar.gz /tmp/kit.tar.gz \
 && grep -qx 'BASE=038b7a6a96ec5ed8de0964ee78aeec52b1c858b0' /src/kit/scripts/build.sh
WORKDIR /src/tensorfold
# build.sh's CKPT=k2 patch set: 0001-0003, in filename order.
RUN n=0; for p in /src/kit/patches/000[123]-*.patch; do \
      echo "apply ${p##*/}"; git apply --check "${p}" && git apply "${p}" || exit 1; n=$((n + 1)); \
    done \
 && test "${n}" = 3
RUN test "$(cat .zig-version)" = 0.17.0 \
 && zig build tf-ergo-cuda fatbins --summary failures -Doptimize=ReleaseFast -Dcpu=baseline \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Dtp-nvcc=/usr/local/cuda/bin/nvcc \
 && install -D -m 0755 zig-out/bin/tf-ergo-cuda /opt/ergo/bin/tf-ergo-cuda
# Build-time sm_121 kernel scan (scan-sm121.py, docs/recipe-authoring.md): no creator image or binary exists, so every
# kernel image the same build installs (`fatbins`) and the engine that embeds them must carry code a GB10 can load.
COPY scan-sm121.py /opt/scan-sm121.py
RUN ls zig-out/fatbin/*.fatbin >/dev/null \
 && python3 /opt/scan-sm121.py $(for f in zig-out/fatbin/*.fatbin; do echo --require $f; done) /opt/ergo/bin/tf-ergo-cuda
RUN mkdir -p /opt/ergo/licenses/tensorfold /opt/ergo/licenses/kit \
 && cp -r LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES /opt/ergo/licenses/tensorfold/ \
 && cp /src/kit/LICENSE /src/kit/NOTICE /src/kit/NOTICE-TensorFold /src/kit/THIRD_PARTY_NOTICES.md /opt/ergo/licenses/kit/ \
 && install -m 0644 /src/kit/scripts/ergo_openai_pc.py /opt/ergo/ergo_openai_pc.py

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
LABEL org.opencontainers.image.source="https://github.com/drowzeys/keys-DGX-Spark-TP4-Ergo-1.1T-exlr8-K2-K2.5-DSpark-CUDA" \
      org.opencontainers.image.revision="76e8304b3264004ab0944f74547044f0c2d4fc61" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1" \
      tf.ref="038b7a6a96ec5ed8de0964ee78aeec52b1c858b0" \
      tf.sm="121" \
      tf.zig="0.17.0"
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libibverbs1 ibverbs-providers rdma-core python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/ergo/ /opt/ergo/
RUN mkdir -p /opt/ergo/lib \
 && curl -fsSL --retry 3 -o /tmp/nccl.whl https://files.pythonhosted.org/packages/65/32/ff4e28cbed87f99fed63df446ef1986e0617842258a3535eaa2ee92d6226/nvidia_nccl_cu13-2.30.4-py3-none-manylinux_2_18_aarch64.whl \
 && echo "e99308a3a89fba78918d50886e81072a6c8b0b4199feb02c3903e63713a6525a  /tmp/nccl.whl" | sha256sum -c - \
 && python3 -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); open("/opt/ergo/lib/libnccl.so.2", "wb").write(z.read("nvidia/nccl/lib/libnccl.so.2")); open("/opt/ergo/licenses/NCCL-License.txt", "wb").write(z.read(next(n for n in z.namelist() if n.endswith("License.txt"))))' /tmp/nccl.whl \
 && echo "0bf24802ae809c796f216ec2a789c74e3dde8d31ac3c27aa068c8ef67e2436dc  /opt/ergo/lib/libnccl.so.2" | sha256sum -c - \
 && rm /tmp/nccl.whl
# libcuda (the driver) comes from the host at run time.
RUN ! ldd /opt/ergo/bin/tf-ergo-cuda /opt/ergo/lib/libnccl.so.2 | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY requirements.lock /opt/ergo/requirements.lock
RUN python3 -m venv /opt/ergo/venv \
 && /opt/ergo/venv/bin/pip install --no-deps --require-hashes --no-cache-dir -r /opt/ergo/requirements.lock \
 && /opt/ergo/venv/bin/python -c "import jinja2.sandbox, tokenizers"
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY start_gate.py /opt/vonk/bin/start_gate.py
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
