FROM vllm/vllm-openai@sha256:ecdf0ccc663d86332459f5a50a38c30861a5079bc3924aa08fdc657ef10dd648

# tonyd2wild's Inkling 2 Mini kit runs vLLM's published Inkling 2 Mini image
# (vllm/vllm-openai:inkling-2-mini, named in its launch scripts); we pin that
# image by digest. Its launch_dflash2.sh tier adds four small vLLM patches
# (dflash2/patches/*.diff) that prepare_dflash2.sh applies on the host and the
# launcher bind-mounts over the image's files; we apply them in the image at
# build time instead, with the creator's sha256 checks (dflash2/SHA256SUMS) on
# the stock files before and the patched files after. We also add the Vonk
# launcher and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark" \
      org.opencontainers.image.revision="2fe0eb57429013c0ccb1c6535339ae61a9e44d9a" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

COPY --chmod=0755 vllm /opt/vonk/bin/vllm
COPY verify-runtime.py /opt/vonk/verify-runtime.py
COPY apply-dflash2.py /opt/vonk/build/apply-dflash2.py
COPY dflash2 /opt/vonk/build/dflash2
COPY LICENSE.upstream /opt/vonk/licenses/tonyd2wild/LICENSE

RUN python3 /opt/vonk/build/apply-dflash2.py /opt/vonk/build/dflash2 \
    && python3 /opt/vonk/verify-runtime.py \
    && cp /opt/vonk/build/dflash2/LICENSE /opt/vonk/licenses/tonyd2wild/LICENSE.dflash2 \
    && rm -rf /opt/vonk/build \
    && chmod -R a+rX /opt/vonk/licenses \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
