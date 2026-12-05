FROM lmsysorg/sglang@sha256:d4a56f6f9356539957974bb4008161b4c08d14a712805ff63eae526f36dbda71
LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang" \
      org.opencontainers.image.revision="168f85b3a1d85935da845cef2dd7fdd777329db1"
RUN curl --fail --location --output /tmp/sglang.tar.gz https://codeload.github.com/sgl-project/sglang/tar.gz/168f85b3a1d85935da845cef2dd7fdd777329db1 \
    && printf '%s  %s\n' f238b43455d01887f40a5652c07e12cb4ca8903d7f4739662cebf99327cc2913 /tmp/sglang.tar.gz | sha256sum --check --strict \
    && mkdir -p /opt/vonk/sglang \
    && tar -xzf /tmp/sglang.tar.gz -C /opt/vonk/sglang --strip-components=1 \
    && rm /tmp/sglang.tar.gz
WORKDIR /opt/vonk/sglang
RUN export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_SGLANG=1.0.0 CARGO_TARGET_DIR=/tmp/h3-image-spark-build \
    && python3 -m pip install --no-cache-dir setuptools-rust setuptools-scm wheel \
    && python3 -m pip install --no-cache-dir --no-build-isolation -e 'python[diffusion]' \
    && python3 -m pip uninstall -y flashinfer-jit-cache-sm80 flashinfer-jit-cache-sm89 \
        flashinfer-jit-cache-sm90a flashinfer-jit-cache-sm100a flashinfer-jit-cache-sm103a \
        flashinfer-jit-cache-sm110a flashinfer-jit-cache-sm120f flashinfer-jit-cache-sm121a \
    && python3 -m pip install --no-cache-dir --no-deps flash-attn-4==4.0.0b38 \
    && python3 -m pip install --no-cache-dir --no-deps flashinfer-cubin==0.7.4 \
        --index-url https://flashinfer.ai/whl/ \
    && python3 -m pip install --no-cache-dir --no-deps flashinfer-jit-cache==0.7.4+cu130 \
        --index-url https://flashinfer.ai/whl/cu130 \
    && rm -rf /tmp/h3-image-spark-build
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN python3 -m pip install --no-cache-dir --no-deps /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && python3 -c 'import importlib.metadata as m, vonk_agent_protocol.job_inputs; assert (m.version("flash-attn-4"), m.version("flashinfer-cubin"), m.version("flashinfer-jit-cache")) == ("4.0.0b38", "0.7.4", "0.7.4+cu130")' \
    && install --directory --mode=0755 /opt/vonk/bin /inputs \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
WORKDIR /state
COPY job.py /opt/vonk/job.py
COPY --chmod=0755 launcher /opt/vonk/bin/pytorch-pipeline
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
USER 10001:10001
ENTRYPOINT []
