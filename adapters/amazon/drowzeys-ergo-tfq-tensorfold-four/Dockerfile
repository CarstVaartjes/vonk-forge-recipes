# drowzeys (keys) keys-DGX-Spark-TP4-Ergo-1.1T-TFQ-3.00-DSpark-CUDA v1.1 at 0661cf1c (Apache-2.0): Amazon Ergo 1.1T on four
# DGX Sparks (TP=4) with TensorFold's TFQ-3.00 weights and Amazon's DSpark draft, served by tf-ergo-cuda, the creator's
# CUDA rank engine (TensorFold 038b7a6a plus the kit's patches 0001 and 0002), and the kit's OpenAI front end.
# The creator publishes no image. install.sh installs the prebuilt engine from the kit's v1.1 release, checked against
# the SHA-256 it pins (BUNDLE_SHA256; BUILD-INFO.txt: built from 038b7a6a + 0001 + 0002 with Zig 0.17.0 and CUDA 13.0,
# sm_121, linking libc only), NCCL 2.30.4's libnccl.so.2 from NVIDIA's nvidia-nccl-cu13 wheel (both SHA-256 pins), and a
# Python venv for the front end (jinja2 and tokenizers; huggingface_hub and xxhash only serve the kit's download
# scripts, which the platform's model cache replaces). This image does the same on CUDA 13.0's runtime image (the
# engine's CUDA), with the front end from the kit archive at the pinned commit, rdma-core's libibverbs and mlx5
# provider (the engine's RoCE transport dlopens libibverbs), the placement wrapper, the start gate and the non-root
# user. The driver supplies libcuda.so.1.
FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
LABEL org.opencontainers.image.source="https://github.com/drowzeys/keys-DGX-Spark-TP4-Ergo-1.1T-TFQ-3.00-DSpark-CUDA" \
      org.opencontainers.image.revision="0661cf1c7277f4424b078aaec196aa4d9c24ca5e" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl libibverbs1 ibverbs-providers rdma-core python3 python3-venv \
 && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/ergo/bin /opt/ergo/lib /opt/ergo/licenses /tmp/bundle /tmp/kit \
 && curl -fsSL --retry 3 -o /tmp/bundle.tar.gz https://github.com/drowzeys/keys-DGX-Spark-TP4-Ergo-1.1T-TFQ-3.00-DSpark-CUDA/releases/download/v1.1/tf-ergo-cuda-tp4-dgx-spark-linux-aarch64-v1.1.tar.gz \
 && echo "30dc5168ce621b3ea2ca2d0e1f9976e5c9a1a1db262cd5d55eb41d531ec4b574  /tmp/bundle.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/bundle.tar.gz -C /tmp/bundle \
 && install -m 0755 /tmp/bundle/tf-ergo-cuda/tf-ergo-cuda /opt/ergo/bin/tf-ergo-cuda \
 && cp -r /tmp/bundle/tf-ergo-cuda/LICENSE /tmp/bundle/tf-ergo-cuda/LICENSES /tmp/bundle/tf-ergo-cuda/NOTICE \
      /tmp/bundle/tf-ergo-cuda/NOTICE-TensorFold /tmp/bundle/tf-ergo-cuda/THIRD_PARTY_NOTICES.md \
      /tmp/bundle/tf-ergo-cuda/BUILD-INFO.txt /opt/ergo/licenses/ \
 && curl -fsSL --retry 3 -o /tmp/kit.tar.gz https://codeload.github.com/drowzeys/keys-DGX-Spark-TP4-Ergo-1.1T-TFQ-3.00-DSpark-CUDA/tar.gz/0661cf1c7277f4424b078aaec196aa4d9c24ca5e \
 && echo "d077f6fce8017d916a86fb6e3c568c226ae0587d36c2484b81afa01183f176b4  /tmp/kit.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/kit.tar.gz --strip-components=1 -C /tmp/kit \
 && install -m 0644 /tmp/kit/scripts/ergo_openai_pc.py /opt/ergo/ergo_openai_pc.py \
 && curl -fsSL --retry 3 -o /tmp/nccl.whl https://files.pythonhosted.org/packages/65/32/ff4e28cbed87f99fed63df446ef1986e0617842258a3535eaa2ee92d6226/nvidia_nccl_cu13-2.30.4-py3-none-manylinux_2_18_aarch64.whl \
 && echo "e99308a3a89fba78918d50886e81072a6c8b0b4199feb02c3903e63713a6525a  /tmp/nccl.whl" | sha256sum -c - \
 && python3 -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); open("/opt/ergo/lib/libnccl.so.2", "wb").write(z.read("nvidia/nccl/lib/libnccl.so.2")); open("/opt/ergo/licenses/NCCL-License.txt", "wb").write(z.read(next(n for n in z.namelist() if n.endswith("License.txt"))))' /tmp/nccl.whl \
 && echo "0bf24802ae809c796f216ec2a789c74e3dde8d31ac3c27aa068c8ef67e2436dc  /opt/ergo/lib/libnccl.so.2" | sha256sum -c - \
 && rm -rf /tmp/bundle /tmp/bundle.tar.gz /tmp/kit /tmp/kit.tar.gz /tmp/nccl.whl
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
