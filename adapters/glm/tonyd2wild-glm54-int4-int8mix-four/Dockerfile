FROM docker.io/vllm/vllm-openai@sha256:81ec2fad27c37c86ad0cc6bec1ba667d84a249eb837cbdc22ea6066a323138a4

LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/GLM-5.4-Int4-Int8Mix-4x-DGX-Spark" \
      org.opencontainers.image.revision="04bb5b33f3b938543df8bd6b8ddaa27d54b23eb3" \
      org.opencontainers.image.licenses="Apache-2.0"

# tonyd2wild's GLM 5.4 launch (engine/launch/launch-glm54-v2.sh) runs the linux/arm64 image of the
# vllm/vllm-openai:glm54 manifest list he tested (sha256:bde579c2..., vLLM 0.1.dev26450+g3f71d086c) with
# eleven overlay files bind-mounted over its site-packages and a small RDMA helper library built inside
# the same image (engine/roce_1shot/build.sh). Both are baked in here because the runtime root is
# read-only. The overlays replace files of exactly this image, so its stock files are checked against the
# creator's digests first. On top: the Vonk placement launcher with its peer watchdog and the runtime user.
ARG SITE=/usr/local/lib/python3.14/dist-packages
USER root
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]
COPY engine/SHA256SUMS engine/STOCK_SHA256SUMS /opt/vonk/build/
RUN cd ${SITE} && sha256sum --quiet -c /opt/vonk/build/STOCK_SHA256SUMS
COPY engine/overlays/vllm/ ${SITE}/vllm/
COPY engine/roce_1shot/roce_1shot_verbs.cpp /opt/vonk/build/
COPY LICENSE engine/licenses/ /opt/vonk/licenses/tonyd2wild/
COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY cap-vllm-media.py verify-runtime.py /opt/vonk/build/

RUN (cd ${SITE} && sha256sum --quiet -c /opt/vonk/build/SHA256SUMS) \
    && mkdir -p /opt/flash-syslib \
    && g++ -O3 -shared -fPIC -std=c++17 /opt/vonk/build/roce_1shot_verbs.cpp -o /opt/flash-syslib/libroce_1shot_verbs.so -libverbs -lpthread \
    && python3 /opt/vonk/build/cap-vllm-media.py \
    && python3 /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
