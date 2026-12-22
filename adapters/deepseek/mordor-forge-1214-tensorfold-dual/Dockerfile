# mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks (Apache-2.0): the creator's TensorFold fork (Gdetrane/TensorFold, Apache-2.0)
# for DeepSeek-V4.1-Flash-1214 on two DGX Sparks (sm_121). The kit publishes no image (its spark-setup builds engine/Containerfile on
# each Spark), so this is that build: engine/Containerfile's two stages, the second on its BASE_IMAGE, with the kit and the engine
# fetched at the commits in kit-lock.json (written by tools/recipes-cli kit-pins lock from the kit's TENSORFOLD_FORK_URL and
# TENSORFOLD_FORK_TAG).
# Four differences: the builder is CUDA 13.5.0, because the creator audited dsv41_pfdense_v4.fatbin with nvcc 13.5.37 (the engine's
# wireproof/models/gb10_sm121_prefill_woa4), while BASE_IMAGE's nvcc 13.3.73 spills a register in it, which the audit in the
# creator's build_spark_kernels.sh refuses; the engine is compiled for the GB10's cores by name (-Dcpu=cortex_a725) because this
# image is not built on the Spark that runs it; the offline input tools and their `pip install safetensors` are left out (the
# weight pack ships their output); and Zig comes from ziglang.org only (the kit's second source). Then the thin Controller layer:
# the creator's environment profile, the launcher, links from the creator's container paths to the Model mounts, the licence texts
# and the non-root user.
FROM nvcr.io/nvidia/cuda:13.5.0-devel-ubuntu24.04@sha256:b3334ee11120210fb23887a797905003c170b5566101931d99c19413ed32b80d AS builder
ENV DEBIAN_FRONTEND=noninteractive
RUN /usr/local/cuda/bin/nvcc --version | grep -F V13.5.37
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git python3 xz-utils \
    && rm -rf /var/lib/apt/lists/*

# engine/Containerfile's ZIG_VERSION and ZIG_SHA256_AARCH64.
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
    && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz \
    && test "$(/opt/zig/zig version)" = 0.17.0

# The kit and the engine by the commits in kit-lock.json, each checked by commit after the fetch.
COPY kit-lock.json /opt/vonk-build/kit-lock.json
RUN set -- $(python3 -c 'import json; d = json.load(open("/opt/vonk-build/kit-lock.json")); k = d["kit"]; e = d["dependencies"]["engine"]; print(k["repo"], k["commit"], e["repo"], e["commit"], e["ref"])') \
    && fetch() { git init -q "$1" && git -C "$1" fetch -q --depth 1 "https://github.com/$2.git" "$3" \
         && git -C "$1" checkout -q --detach FETCH_HEAD && test "$(git -C "$1" rev-parse HEAD)" = "$3"; } \
    && fetch /kit "$1" "$2" && fetch /src/tensorfold "$3" "$4" \
    && echo "tensorfold@$5" > /kit/engine-id

# engine/Containerfile's build: the server, the rank 1 follower and the embedded kernels, then the runtime kernels its script
# compiles for sm_121 and audits, with their checksums.
WORKDIR /src/tensorfold
RUN /opt/zig/zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=fast -Dcpu=cortex_a725 \
      --prefix /opt/tensorfold -j"$(nproc)" install native \
    && test -x /opt/tensorfold/native/bin/tensorfold-native \
    && test -x /opt/tensorfold/bin/tf-dsv41-lanes \
    && test -x /opt/tensorfold/bin/tf-dsv41-rank-cache \
    && test -x /opt/tensorfold/bin/tf-dsv41-tfq3-check \
    && NVCC=/usr/local/cuda/bin/nvcc SM=121 tools/dsv41-zig/build_spark_kernels.sh /opt/tensorfold/kernels \
    && (cd /opt/tensorfold/kernels && sha256sum -c SHA256SUMS.kernels) \
    && mkdir -p /opt/tensorfold/share/doc/tensorfold \
    && cp -a LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES docs/PROVENANCE_AND_UPSTREAM_AUDIT.md /opt/tensorfold/share/doc/tensorfold/ \
    && cp -a tools/dsv41-zig/ATTRIBUTION.md /opt/tensorfold/share/doc/tensorfold/DSV41-ATTRIBUTION.md

# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md): each runtime kernel image must carry one that
# loads. The engine's embedded kernels come from the same nvcc with -Dsm=121 and cuobjdump does not list them.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py \
      $(find /opt/tensorfold/kernels -name '*.fatbin' -printf '--require %p ') \
      $(find /opt/tensorfold/bin /opt/tensorfold/native -type f)

FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3
LABEL org.opencontainers.image.source="https://github.com/mordor-forge/DeepSeek-v4.1-Flash-1214-2x-DGX-Sparks" \
      org.opencontainers.image.revision="6fad86c1bb8b9f981910377eb6357cbdeac1416c" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libibverbs1 librdmacm1 ibverbs-providers rdma-core \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /opt/tensorfold /opt/tensorfold
COPY --from=builder /kit/engine/env.direct-fp8-1214.example /kit/engine-id /opt/vonk/kit/

# libcuda comes from the host driver at run time. The engine decodes JPEG and WebP images with Pillow in an isolated Python.
RUN ! ldd /opt/tensorfold/native/bin/tensorfold-native /opt/tensorfold/bin/tf-dsv41-lanes \
       | grep "not found" | grep -v -e libcuda.so -e libnvidia
RUN python3 -I -c 'from PIL import features; assert features.check("jpg") and features.check("webp")'

# The creator's container paths, as links into the platform's Model mounts.
RUN ln -s /models/target/dense-overlay /model && ln -s /models/target/kit /kit && ln -s /models/target/rank-cache /rank-cache \
    && ln -s /models/target/tfpw /tfpw && ln -s /models/target/tables /tfq3 && ln -s /models/engram /engram

COPY licenses /opt/vonk/licenses
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# engine/Containerfile's paths of the runtime kernels, then the managed cache.
ENV PATH=/opt/tensorfold/native/bin:/opt/tensorfold/bin:${PATH} \
    TF_DS_TFQ3_FATBIN=/opt/tensorfold/kernels/dsv41_tfq3.fatbin \
    TF_DS_TFQ3_JOIN_FATBIN=/opt/tensorfold/kernels/dsv41_tfq3_join.fatbin \
    TF_DS_DENSE3_FATBIN=/opt/tensorfold/kernels/dsv41_dense3_v4.fatbin \
    TF_DS_PFDENSE_FATBIN=/opt/tensorfold/kernels/dsv41_pfdense_v4.fatbin \
    TF_DS_X3PF_FATBIN=/opt/tensorfold/kernels/dsv41_x3pf_v2.fatbin \
    TF_DS_PREFILL_MOE_FATBIN=/opt/tensorfold/kernels/dsv41_prompt_moe.fatbin \
    TF_DS_MHC_PF_FATBIN=/opt/tensorfold/kernels/dsv41_mhc_pf_v2.fatbin \
    TF_DS_INDEX_SCORE_FATBIN=/opt/tensorfold/kernels/dsv41_index_score.fatbin \
    TF_DS_SPARSE_MLA_FATBIN=/opt/tensorfold/kernels/dsv41_sparse_mla_pf.fatbin \
    TF_DS_ENGRAM_FATBIN=/opt/tensorfold/kernels/dsv41_engram_pf.fatbin \
    TF_DS_TREE_FATBIN=/opt/tensorfold/kernels/dsv41_tree_attn.fatbin \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
