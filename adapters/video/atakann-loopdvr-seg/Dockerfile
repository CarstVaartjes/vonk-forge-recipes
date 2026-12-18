FROM docker.io/ultralytics/ultralytics@sha256:97baf8bf16742e6be7bfba5239bbe3b1ffbccf8d8fb434d54282ce15ddc466f7

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="d4a86e93099cfb8105dd4a786751c99a8c8b5a0f" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0 AND AGPL-3.0-only"

# atakann's images/loopdvr (unchanged since a2fccb1): LoopDVR (Intellindust AI Lab, Apache-2.0) at the pinned commit next
# to Ultralytics YOLO26 on the ultralytics/ultralytics:latest-nvidia-arm64 image of 2026-10-29 (NGC PyTorch 26.08, torch
# 2.14), pinned by its arm64 digest. LoopDVR is plain PyTorch with no CUDA extensions, so it runs on this torch as it is.
# ffmpeg converts OpenCV's MPEG-4 output to H.264, as in the kit. The kit's DeepStream sample clip, the LoopSeg-X
# checkpoint and YOLO26x-seg are not in the image: the job takes its own video and the recipe mounts both checkpoints
# as Models. The recipe runs as your user, offline, with nothing to install at run time. We add the Vonk job runner,
# the job-input contract (the wheel needs pydantic 2.13.5, one patch release above the image's) and the runtime user.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
ARG LOOPDVR_SHA=60fb9e66f9214e8ea41f85e9062807a042242692
RUN git clone https://github.com/Intellindust-AI-Lab/LoopDVR.git /opt/loopdvr \
    && cd /opt/loopdvr && git checkout "$LOOPDVR_SHA" && rm -rf .git && chmod -R a+rX /opt/loopdvr
COPY requirements.lock /opt/vonk/requirements.lock
RUN PIP_CONSTRAINT= pip install --no-cache-dir --no-deps --require-hashes -r /opt/vonk/requirements.lock
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN PIP_CONSTRAINT= python3 -m pip install --no-cache-dir --no-deps /opt/vonk/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && python3 -c "import vonk_agent_protocol.job_inputs, pydantic, cv2, ultralytics; assert pydantic.VERSION == '2.13.5'" \
    && python3 -c "import sys; sys.path.insert(0, '/opt/loopdvr'); from loopdvr.build import build_model, load_config; from loopdvr.inference import predict_image; from loopdvr.visualization import draw_predictions" \
    && ffmpeg -version \
    && install --directory --mode=0755 /opt/vonk/bin /inputs \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0770 --owner=10001 --group=10001 /state /outputs
COPY job.py /opt/vonk/job.py
COPY --chmod=0755 launcher /opt/vonk/bin/pytorch-pipeline
ENV HOME=/state YOLO_AUTOINSTALL=false YOLO_OFFLINE=true YOLO_CONFIG_DIR=/outputs/cache/ultralytics
WORKDIR /state
USER 10001:10001
ENTRYPOINT []
