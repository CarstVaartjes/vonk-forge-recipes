FROM docker.io/vllm/vllm-openai@sha256:62a04f232f8b72cbf38ff02e0fe389b9a48c678c5febeef0d8c5f33ebf515c9c

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's images/vllm-mimo-nvfp4 (the kit's dgx-spark-recipes/vllm-mimo-nvfp4:f2f9edc-9728c5e), one image
# for the kit's two recipes that run it: MiMo V2.6 Flash NVFP4 on two Sparks and Ling 3.2 Air NVFP4 on one.
# The vLLM nightly f2f9edcac (linux/arm64, pinned by digest), which serves bailing_moe_v3 natively, plus
# the two model files of vllm-project/vllm#70196 (commit 9728c5ee9), copied in exactly as upstream
# does. Without them NVIDIA's MiMo-V2.6-Flash-RL NVFP4 checkpoint stops at load or answers NaN:
# mimo_v2.py loads the NVFP4 fused qkv_proj and the dense MLP's block-FP8 scales, mimo_v2_mtp.py
# gives the MTP draft its own quantization config; they do not touch Ling. We add the launcher (the
# Controller rendezvous with its peer watchdog for the two-Spark launch, vLLM as is on one Spark) and
# the runtime user.
ARG V=/usr/local/lib/python3.14/dist-packages/vllm
COPY images/vllm-mimo-nvfp4/mimo_v2.py images/vllm-mimo-nvfp4/mimo_v2_mtp.py ${V}/model_executor/models/
COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY verify-runtime.py /opt/vonk/build/

RUN python3 /opt/vonk/build/verify-runtime.py \
    && rm -rf /opt/vonk/build \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
