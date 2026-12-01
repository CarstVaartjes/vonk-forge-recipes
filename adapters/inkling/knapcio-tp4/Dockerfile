FROM lmsysorg/sglang@sha256:bc811ac7ac68c6fca116a49750baca817b8613a30abface8a347682b55d132e3

# knapcio's Inkling 2 Mini four-Spark TP4 kit runs SGLang's published inkling-2-mini image (lmsysorg/sglang, pinned by
# digest in scripts/launch-tp4.sh) with the kit's speed overlays (overlay/), the TP4 helpers (tp4/: the DFlash2 TP
# pre-patch and the sitecustomize that installs the RoCEnante hooks) and the RoCEnante adapter (roce/) mounted from the
# head node's checkout; we pin that image by arm64 digest and bake all three in. The kit's other host inputs become
# build steps: NCCL 2.30.7 (a host directory the kit LD_PRELOADs) is installed at /opt/vonk/lib/libnccl.so.2 (the
# launcher preloads it), the image's b12x RDMA proxy (build_proxy.sh runs the same build in a throwaway CPU container
# before every boot) is compiled into /opt/inkling-roce-proxy, and the DFlash2 drafter's SGLang support file (the kit
# runs it, after its TP pre-patch, in every container at start) is fetched at the drafter revision, checked against the
# kit's sha256, pre-patched and run once as root, which patches the installed SGLang.
LABEL org.opencontainers.image.source="https://github.com/knapcio/Inkling-2-Mini-4x-DGX-Spark-TP4" \
      org.opencontainers.image.revision="c0f5f1cdb1a866d8d302160c4a03b4e003cac0cd" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

ARG DFLASH2_FILE_SHA256=14223ae2f3aa1d661da67cf0143ec33070d952a6e28a119e6cec64fcc0bebe50

COPY kit-lock.json /opt/vonk/kit-lock.json
COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve
COPY overlay /opt/inkling-overlay
COPY tp4 /opt/inkling-tp4
COPY roce /opt/inkling-roce
COPY LICENSES /opt/vonk/licenses/knapcio/LICENSES
COPY LICENSE.upstream NOTICE.upstream CREDITS.md /opt/vonk/licenses/knapcio/
COPY install-nccl.py /opt/vonk/build/install-nccl.py
COPY verify-runtime.py /opt/vonk/build/verify-runtime.py
COPY inkling-forced-tool-grammar.py /opt/vonk/build/inkling-forced-tool-grammar.py

RUN DFLASH2_REVISION="$(python3 -c 'import json; print(json.load(open("/opt/vonk/kit-lock.json"))["dependencies"]["drafter"]["revision"])')" \
    && python3 -I -c "import sys, urllib.request; sys.stdout.buffer.write(urllib.request.urlopen(sys.argv[1]).read())" \
      "https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/resolve/${DFLASH2_REVISION}/sglang_inkling_dflash2.py" \
      > /opt/vonk/build/sglang_inkling_dflash2.py \
    && echo "${DFLASH2_FILE_SHA256}  /opt/vonk/build/sglang_inkling_dflash2.py" | sha256sum -c - \
    && python3 -I /opt/inkling-tp4/tp4_dflash2_prepatch.py /opt/vonk/build/sglang_inkling_dflash2.py /opt/vonk/build/dflash2_patch_tp.py \
    && python3 -I /opt/vonk/build/dflash2_patch_tp.py \
    && python3 /opt/vonk/build/inkling-forced-tool-grammar.py \
    && python3 /opt/vonk/build/install-nccl.py \
    && install --directory /opt/inkling-roce-proxy \
    && CUDA_VISIBLE_DEVICES= B12X_ROCE_CACHE_DIR=/opt/inkling-roce-proxy python3 -c 'from b12x.comm.roce import _proxy; print(_proxy._build())' \
    && CUDA_VISIBLE_DEVICES= B12X_ROCE_CACHE_DIR=/opt/inkling-roce-proxy INKLING_TP4_ROCE_PATH=/opt/inkling-roce python3 /opt/inkling-tp4/inkling_sgl_roce.py \
    && python3 /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build \
    && chmod -R a+rX /opt/inkling-overlay /opt/inkling-tp4 /opt/inkling-roce /opt/inkling-roce-proxy /opt/vonk/lib /opt/vonk/licenses \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache \
    && test -x /opt/vonk/bin/sglang-serve

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    SGLANG_DISABLE_USAGE_REPORT=1 \
    PYTHONPATH=/opt/inkling-tp4:/opt/inkling-overlay

WORKDIR /state
USER 10001:10001
ENTRYPOINT []
