# ZackSample/nemotron-image-spark (Apache-2.0) generates images with NVIDIA's Nemotron-Labs-Image-30B-A3B on one DGX
# Spark: vLLM 0.21.0 with three patched files draws the picture as tokens, and NVIDIA's pixel decoder, in the same
# process, turns them into pixels. The kit publishes no image: its README installs vLLM 0.21.0 on torch 2.11.0 for CUDA
# 13.0 with Python 3.12 in a venv. This image starts from vLLM's own 0.21.0 image, which carries that vLLM, torch, CUDA
# and Python, installs the kit's other pins from requirements.lock with --require-hashes (generated from requirements.in
# by the command in its header; torch's own stack is the image's) and runs the kit's patch_vllm.py, which stops the build
# when a line it replaces is not there. server.py, patch_vllm.py and relu2_triton.py are the kit's files, unchanged. No
# weights inside. We add the Vonk job runner, the job-input contract and the runtime user.
# Kit: https://github.com/ZackSample/nemotron-image-spark/tree/18808edb4781fb61bd598abf6809e364819ade6e
# Base: the linux/arm64 image vllm/vllm-openai:v0.21.0, by digest.
FROM docker.io/vllm/vllm-openai@sha256:4f63b83537c4cbd82822403965f395877054dc3b69612e7044ecd649a9badb02

LABEL org.opencontainers.image.source="https://github.com/ZackSample/nemotron-image-spark" \
      org.opencontainers.image.revision="18808edb4781fb61bd598abf6809e364819ade6e" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY requirements.lock vonk_agent_protocol-4.1.0-py3-none-any.whl /opt/vonk/build/
RUN python3 -m pip install --no-cache-dir --require-hashes --no-deps --only-binary=:all: \
        -r /opt/vonk/build/requirements.lock \
    && python3 -m pip install --no-cache-dir --no-deps /opt/vonk/build/vonk_agent_protocol-4.1.0-py3-none-any.whl

COPY server.py patch_vllm.py relu2_triton.py LICENSE /opt/vonk/nemotron-image/
RUN python3 /opt/vonk/nemotron-image/patch_vllm.py \
        "$(python3 -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')" \
    && python3 -c "import einops, instanttensor, torch, transformers, vllm; print(torch.__version__, transformers.__version__, vllm.__version__)" \
    && python3 -c "import vllm.model_executor.models.nemotron_h" \
    && command -v ninja \
    && rm -rf /opt/vonk/build \
    && install --directory --mode=0755 /opt/vonk/bin /inputs \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
COPY job.py /opt/vonk/job.py
COPY --chmod=0755 launcher /opt/vonk/bin/pytorch-pipeline
ENV HOME=/state HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /state
USER 10001:10001
RUN python3 -c "import runpy; runpy.run_path('/opt/vonk/job.py')"
ENTRYPOINT []
