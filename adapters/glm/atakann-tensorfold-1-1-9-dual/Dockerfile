FROM nvcr.io/nvidia/pytorch@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's images/tensorfold: TensorFold's 1.1.9 release binary (Apache-2.0) on NGC PyTorch 26.07, which brings
# CUDA 13, NCCL and verbs for two-Spark ranks; the base is the linux/arm64 manifest of the index digest the kit's
# Dockerfile names, and the release archive and its files are checked against their sha256 exactly as the kit does.
# We add the Controller launcher, which maps the Controller's rendezvous onto the kit's TF_GLM_WORLD, TF_GLM_RANK
# and NCCL_COMM_ID environment and keeps each rank on the CPUs the kit pins, and the runtime user.
ARG TF_VERSION=1.1.9
ARG TF_SHA256=e1d36b67f0298ee1cacf4f6c40482bbc3a4f539c771d01006bf7f6e0927c669a
RUN curl -fsSL -o /tmp/tf.tgz \
      https://github.com/ashhart/TensorFold/releases/download/v${TF_VERSION}/tensorfold-${TF_VERSION}-linux-aarch64.tar.gz && \
    echo "${TF_SHA256}  /tmp/tf.tgz" | sha256sum -c - && \
    mkdir /opt/tensorfold && tar xzf /tmp/tf.tgz -C /opt/tensorfold --strip-components=1 && rm /tmp/tf.tgz && \
    cd /opt/tensorfold && sha256sum -c SHA256SUMS

COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve

RUN test -x /opt/tensorfold/bin/tensorfold-native \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
COPY LICENSE /opt/vonk/LICENSE.dgx-spark-recipes
USER 10001:10001
ENTRYPOINT []
