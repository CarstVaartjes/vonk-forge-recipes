# Vonk Forge packaging of Reederey87/glm53-flash-exl3-2x-dgx-spark v1.6.0
# (commit aad6481c). Everything above the "Vonk Controller entrypoint" section is
# upstream's Dockerfile: the digest-pinned GLM-5.3 day-0 arm64 vLLM image, the
# exllamav3 source build with the fat-expert kernels and ticket scheduler, and
# the build-time patches. Upstream's start.sh additionally applies a second
# sequence of overlay patches every time it starts a container (bind-mounted
# from the repo); the read-only, non-root Vonk runtime cannot do that, so the
# same sequence, in start.sh's order, is applied once at build time below.
# Differences inside the upstream section: (1) the catalog's Dockerfile reader
# treats any line that starts with "from" as a FROM instruction, so the five
# Python "from ... import ..." lines in upstream's inline heredocs are spelled as
# equivalent import statements; (2) the platform's source policy refuses
# Dockerfile heredocs, so those three scripts live unchanged in vonk-patches/
# and run from there.
#
# EXL3 weights, not NVFP4: this overlay is the MLA/KV geometry, not the GEMM.
# Do not pass --moe-backend marlin; that flag is the NVFP4 FLASHINFER_CUTLASS
# workaround and is the wrong backend for an EXL3 checkpoint.
#
# The stock image cannot serve this checkpoint on GB10. GLM-5.3-Flash is
# NoPE MLA (qk_rope_head_dim=0, d_qk=512), and on SM12x the only sparse-MLA backend is
# FLASHINFER_MLA_SPARSE_SM120, whose impl mandates the packed fp8_ds_mla record. Two
# things then reject it:
#
#   1. concat_and_cache_mla (csrc/.../cache_kernels.cu:866) -> "pe_dim must be 64 for
#      fp8_ds_mla", because the 656 B record is 512 NoPE + 16 B scales + 128 B RoPE.
#   2. flashinfer/mla/_core.py:583 -> the SM120 sparse entry requires kv_lora_rank=512,
#      qk_rope_head_dim=64 and query head dim 576.
#
# FlashInfer instantiates three SM120 sparse-MLA model types
# (flashinfer/mla/_sparse_mla_sm120.py:125-170): DSV3_2 and GLM_NSA at d_qk=576 /
# 656 B with topk in {128,512,1024,2048}, and DSV4 at d_qke=512 / 584 B (448 fp8 +
# 64 bf16 + 8 B footer) with topk in {128,512,1024} only. GLM-5.3-Flash needs
# d_qk=512 with index_topk=2048, which no kernel instantiates, and its uniform 512-dim
# latent does not fit the DSv4 448/64 split.
#
# So run it in the GLM_NSA geometry the GLM-5.2 line already uses: zero-pad the 512-dim
# latent to 576. A zero RoPE block adds nothing to the QK dot, softmax is unchanged, and
# the value is taken from the 512 NoPE region (d_v=512), so the result is exact. It costs
# 656 B/token instead of ~528 (~24% more DSA KV over 11 DSA layers) and needs no kernel
# work. MLAAttentionSpec.real_page_size_bytes already allocates block_size * 656 for
# fp8_ds_mla on non-deepseek_v4 models, so allocation already matches.
#
# The impl also inherits MLAAttentionImpl.forward_mha, which raises NotImplementedError
# (only the SM100 sibling gets a real one via SparseMLACommonImpl). Declaring
# supports_dense_mha_prefill=False routes prefill through the same top-k MQA kernel --
# the same declaration rocm_aiter_mla_sparse.py:668 makes -- which is the model's own
# sparse semantics, and it also clears the builder's prefill metadata so use_dense_mha
# can never select the missing path.
#
# Third, the SM120 impl passes index_topk as both the page-table width and the top-k,
# which this checkpoint breaks: index_kpool=4 widens the indexer's top-k buffer past
# index_topk and rounds it up to a multiple of 128 (2048 -> 2176), so the kernel rejects
# the table ("expects sparse block_tables shape (256, 1, 2048), got (256, 1, 2176)").
# The SM100 sibling treats sparse_mla_top_k as page-table *capacity* and bounds each
# query by its own valid count (flashinfer_mla_sparse.py:461-476), so ask the index
# converter for those counts and pass the buffer width. Zero-length rows are pointed at
# slot 0 with length 1 and their output zeroed afterwards, mirroring the same file's
# empty-row handling.
#
# Capacity alone is not enough on SM120: the top-k width is a kernel template parameter,
# not a runtime bound. sparse_mla_sm120_prefill.cu:220 rejects any GLM_NSA/DSV3_2 prefill
# with topk != 2048, its dual-cache (two-segment) dispatcher is DSV4-only (line 406), and
# the DSV4 dual path hardcodes a 128-wide primary. _DECODE_DSV3_2_DISPATCH likewise only
# instantiates topk in {128,512,1024,2048}. So the candidate set has to be exactly 2048
# wide, while this model's indexer emits up to 2051: 512 pools expanded by index_kpool=4,
# plus an always-selected tail of up to kpool-1 tokens that have no compressed pool entry
# yet (glm5next/nvidia/model.py:606-616, ops/kpool_compress.py:950-967).
#
# Fourth, the indexer's DeepGEMM paged-MQA page size. deepgemm attention.hpp:320 accepts
# block_kv in {32,64,128} on sm_10x but only 64 on sm_120 (non-FP4 cache), while
# vllm/utils/deep_gemm.py hardcodes PAGED_MQA_PAGE_SIZES = (32, 64) arch-blind. The kpool
# indexer's storage block is block_size // index_kpool, and cuda.py aligns block_size to
# index_kpool * min(PAGED_MQA_PAGE_SIZES) = 128; the hybrid KDA page constraint then
# lands on block_size 1664, giving a 416-entry storage block. 416 is not a multiple of
# 64, so compressed_kernel_block_size (v1/worker/utils.py:69) falls back to a 32-entry
# page and DeepGEMM asserts. Aligning to index_kpool * 64 = 256 moves block_size to 1792,
# whose 448-entry storage block does tile by 64.
#
# That raise also has to not change the MLA kernel page: select_kernel_block_size walks
# the backend's int sizes in descending order, so [64, 256] would pick 256 for a 1792
# manager block, and every GLM_NSA/DSV3_2 kernel is instantiated at PAGE_BLOCK_SIZE=64
# only (_DECODE_DSV3_2_PAGE_BLOCK_SIZE, launch_prefill_sg<..., 2048, 64>). At block_size
# 1664 that was masked -- 256 does not divide 1664 -- so pin the SM120 backend to [64].
#
# Drop the lowest-ranked selected pool instead of the tail: expand 511 pools (2044
# tokens) + 3 tail = 2047 candidates in a 2048-wide buffer. That gives up 4 of 2048
# candidate tokens (0.2%), the *last* ones in top-k rank order, and keeps the recent
# tail, which carries the highest attention weight in a causal model and can never be
# recovered from the pools. The alternative -- truncating the 2051-wide row to 2048 --
# drops exactly that tail. select_k stays 512, so the indexer keeps its fused top-k fast
# path (sparse_attn_indexer_kpool.py:810 gates on select_k in {512,1024,2048}).
#
# GB10 extras on top of the SM12x overlay: FlashInfer's sparse-MLA autotune and
# fused_moe gemm1/gemm2 autotune kill rank 0 on SM121, and PDL lowering races
# KDA state kernels here, so skip both and gate PDL to Hopper / SM10x.
#
# Build (context = repo root, aarch64 host):
#   docker build -t glm53-flash-sm121:local .

FROM docker.io/vllm/vllm-openai@sha256:905c02933be6021301db2dc284e24e3727467aa3a0f63b41d609885778a07bce

LABEL org.opencontainers.image.source="https://github.com/Reederey87/glm53-flash-exl3-2x-dgx-spark" \
      org.opencontainers.image.revision="aad6481c94b20ef4853ea07819f3f4ea2ec18f33" \
      org.opencontainers.image.version="1.6.0" \
      org.opencontainers.image.licenses="Apache-2.0"

COPY vonk-patches/patch_sm120_sparse_mla_nope.py /opt/glm53/vonk-patches/patch_sm120_sparse_mla_nope.py
RUN python3 /opt/glm53/vonk-patches/patch_sm120_sparse_mla_nope.py

COPY vonk-patches/check_sm120_sparse_mla_nope.py /opt/glm53/vonk-patches/check_sm120_sparse_mla_nope.py
RUN python3 /opt/glm53/vonk-patches/check_sm120_sparse_mla_nope.py

# EXL3/MCG trellis for routed experts (compiled for SM121, not SM120 cubins).
# Python overlay (exl3.py) is copied AFTER the CUDA compile so edits do not
# rebuild exllamav3_ext. The aarch64 stub patch must stay in this layer.
COPY overlay/patch_exl3_ext_aarch64.py /opt/glm53/patch_exl3_ext_aarch64.py
COPY overlay/patch_exl3_fat_kernel.py /opt/glm53/patch_exl3_fat_kernel.py
COPY overlay/exl3_fat_gemm.cu /opt/glm53/exl3-fat-kernel/exl3_fat_gemm.cu
COPY overlay/exl3_fat_gemm.cuh /opt/glm53/exl3-fat-kernel/exl3_fat_gemm.cuh
COPY overlay/exl3_fat_moe.cu /opt/glm53/exl3-fat-kernel/exl3_fat_moe.cu
COPY overlay/exl3_fat_moe.cuh /opt/glm53/exl3-fat-kernel/exl3_fat_moe.cuh
COPY overlay/patch_exl3_ticket_scheduler.py /opt/glm53/patch_exl3_ticket_scheduler.py
COPY overlay/exl3-ticket/ /opt/glm53/exl3-ticket/

ARG EXLLAMAV3_COMMIT=5be886578ec80324c2c715269387be2058724b6e
ARG EXLLAMAV3_VERSION=1.4.9
# The version assertion below binds this immutable source pin to v1.4.9. The six
# EXL3 quant/MoE files used here are byte-identical to v1.4.7, so the ticket
# scheduler installer skips the native set. It remains for historical c5d9c657.
# --build-arg GLM53_EXL3_TICKET_SCHEDULER=0 still skips the overlay.
# Rollback at runtime = previous image tag + .env IMAGE= flip (the scheduler
# is compile-time, not a runtime knob).
ARG GLM53_EXL3_TICKET_SCHEDULER=1
ENV GLM53_EXL3_TICKET_SCHEDULER=${GLM53_EXL3_TICKET_SCHEDULER}
ENV TORCH_CUDA_ARCH_LIST=12.1a
ENV FLASHINFER_CUDA_ARCH_LIST=12.1a
ENV MAX_JOBS=8
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}

COPY vonk-patches/patch_exl3_quantization_registry.py /opt/glm53/vonk-patches/patch_exl3_quantization_registry.py
RUN python3 /opt/glm53/vonk-patches/patch_exl3_quantization_registry.py

# The vLLM image keeps CUDA toolkit headers under nvidia/cu13 (cusparse.h), not
# /usr/local/cuda/include. ExLlamaV3 also ships AVX2/AVX512 CPU targets and,
# from v1.4.7, an unguarded x86 CPU-MoE TU; stub them so the SM121 GEMM still
# builds. Do not copy published x86_64 wheels onto these aarch64 nodes.
RUN set -eux; \
    mkdir -p /tmp/exllamav3; \
    curl -fsSL "https://github.com/turboderp-org/exllamav3/archive/${EXLLAMAV3_COMMIT}.tar.gz" \
      | tar -xz -C /tmp/exllamav3 --strip-components=1; \
    python3 -c "from pathlib import Path; p = Path('/tmp/exllamav3'); assert (p/'exllamav3/modules/quant/exl3.py').is_file(); ver = (p/'exllamav3/version.py').read_text(); assert '${EXLLAMAV3_VERSION}' in ver, ver"; \
    python3 /opt/glm53/patch_exl3_ext_aarch64.py /tmp/exllamav3/exllamav3/exllamav3_ext; \
    python3 /opt/glm53/patch_exl3_fat_kernel.py /tmp/exllamav3/exllamav3/exllamav3_ext /opt/glm53/exl3-fat-kernel; \
    python3 /opt/glm53/patch_exl3_ticket_scheduler.py /tmp/exllamav3/exllamav3/exllamav3_ext; \
    python3 -c "from pathlib import Path; root = Path('/tmp/exllamav3/exllamav3/exllamav3_ext'); markers=(b'immintrin.h', b'__builtin_ia32_pause', b'_mm_pause', b'__attribute__((target(\"avx', b'target_clones(\"avx', b'__builtin_cpu_supports'); hits=[p for p in root.rglob('*') if p.suffix in {'.c','.cpp','.h','.hpp','.cu','.cuh'} and any(m in p.read_bytes() for m in markers)]; assert not hits, hits; moe=(root/'cpu'/'moe_mul1.cpp'); assert moe.is_file() and 'GLM53_AARCH64_CPU_MOE_STUB' in moe.read_text(); handoff=(root/'cpu'/'moe_handoff.cu').read_text(); assert 'GLM53_AARCH64_CPU_PAUSE_STUB' in handoff; assert 'is_f16c_supported' in (root/'avx2_target.h').read_text(); assert 'bool is_f16c_supported() { return false; }' in (root/'avx2_target.cpp').read_text(); bind=(root/'bindings.cpp').read_text(); assert 'exl3_fat_gemm' in bind and 'exl3_fat_moe' in bind"; \
    export CPATH="/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include${CPATH:+:$CPATH}"; \
    export CPLUS_INCLUDE_PATH="/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"; \
    export C_INCLUDE_PATH="/usr/local/lib/python3.12/dist-packages/nvidia/cu13/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"; \
    cd /tmp/exllamav3; \
    TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=8 \
      pip install --no-deps --no-build-isolation --no-cache-dir .; \
    python3 -c "import torch; import exllamav3_ext; assert hasattr(exllamav3_ext, 'exl3_moe'), dir(exllamav3_ext); assert hasattr(exllamav3_ext, 'exl3_fat_gemm'), dir(exllamav3_ext); assert hasattr(exllamav3_ext, 'exl3_fat_gemm_scatter'), dir(exllamav3_ext); assert hasattr(exllamav3_ext, 'exl3_fat_moe_gather'), dir(exllamav3_ext); print('exllamav3_ext', exllamav3_ext.__file__, 'exl3_moe=yes fat_gemm=yes fat_moe=yes')"; \
    if [ "${GLM53_EXL3_TICKET_SCHEDULER}" = "1" ]; then \
      python3 -c "import torch, exllamav3_ext; doc = exllamav3_ext.exl3_moe.__doc__ or ''; assert 'num_active' in doc or 'arg29' in doc or doc.count('arg') >= 30, 'ticket scheduler (d5e4361) not applied'; print('exl3_moe num_active=yes (ticket scheduler)')"; \
    else \
      echo 'GLM53_EXL3_TICKET_SCHEDULER=0: skipping ticket-scheduler assertion'; \
    fi; \
    rm -rf /tmp/exllamav3 /root/.cache/pip

# Keep this AFTER the CUDA compile layer so Python-only hook edits do not
# rebuild exllamav3_ext. Exl3Config.override_quantization_method requires
# "exl3" in ModelConfig's ordered overrides list.
COPY overlay/exl3.py /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/exl3.py
COPY overlay/exl3_namespace.py /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/quantization/exl3_namespace.py
COPY overlay/patch_model_overrides.py /opt/glm53/patch_model_overrides.py
COPY overlay/dflash2_model.py /opt/glm53/dflash2_model.py
COPY overlay/dflash2_speculator.py /opt/glm53/dflash2_speculator.py
COPY overlay/patch_dflash2.py /opt/glm53/patch_dflash2.py
COPY overlay/patch_glm_eagle3.py /opt/glm53/patch_glm_eagle3.py
COPY overlay/patch_glm5_drafter_group.py /opt/glm53/patch_glm5_drafter_group.py
COPY tests/test_exl3_overlay.py /opt/glm53/test_exl3_overlay.py
COPY tests/test_dflash2.py /opt/glm53/test_dflash2.py
COPY tests/test_glm_eagle3.py /opt/glm53/test_glm_eagle3.py
COPY tests/test_glm_video_placeholders.py /opt/glm53/test_glm_video_placeholders.py
COPY overlay/patch_prefix_cache_sparse_miss_metric.py /opt/glm53/patch_prefix_cache_sparse_miss_metric.py
COPY files/chat_template.jinja /opt/glm53/chat_template.jinja
COPY overlay/patch_glm_video_placeholders.py /opt/glm53/patch_glm_video_placeholders.py
COPY overlay/patch_suppress_stops_in_reasoning.py /opt/glm53/patch_suppress_stops_in_reasoning.py
COPY tests/test_suppress_stops.py /opt/glm53/test_suppress_stops.py
COPY overlay/patch_scheduler_decode_floor.py /opt/glm53/patch_scheduler_decode_floor.py
COPY tests/test_scheduler_decode_floor.py /opt/glm53/test_scheduler_decode_floor.py
COPY overlay/patch_hybrid_prefix_hit.py /opt/glm53/patch_hybrid_prefix_hit.py
COPY tests/test_hybrid_prefix_hit.py /opt/glm53/test_hybrid_prefix_hit.py
COPY overlay/patch_xgrammar_termination.py /opt/glm53/patch_xgrammar_termination.py
COPY tests/test_xgrammar_termination.py /opt/glm53/test_xgrammar_termination.py
COPY overlay/patch_cache_reset.py /opt/glm53/patch_cache_reset.py
COPY tests/test_cache_reset_endpoint.py /opt/glm53/test_cache_reset_endpoint.py
COPY overlay/patch_kpool_tail_slotmap.py /opt/glm53/patch_kpool_tail_slotmap.py
COPY tests/test_kpool_tail_slotmap.py /opt/glm53/test_kpool_tail_slotmap.py
RUN python3 /opt/glm53/patch_model_overrides.py
RUN python3 /opt/glm53/patch_dflash2.py
RUN python3 /opt/glm53/patch_glm_eagle3.py
RUN python3 /opt/glm53/patch_glm5_drafter_group.py
RUN python3 /opt/glm53/patch_suppress_stops_in_reasoning.py
RUN python3 /opt/glm53/patch_scheduler_decode_floor.py
RUN python3 /opt/glm53/patch_hybrid_prefix_hit.py
RUN python3 /opt/glm53/patch_xgrammar_termination.py
RUN python3 /opt/glm53/patch_cache_reset.py
RUN python3 /opt/glm53/patch_kpool_tail_slotmap.py
RUN GLM53_PREFIX_CACHE_SPARSE_MISS_METRIC=1 python3 /opt/glm53/patch_prefix_cache_sparse_miss_metric.py

RUN EXL3_SELFCHECK_GPU=0 python3 /opt/glm53/test_exl3_overlay.py \
    && python3 /opt/glm53/test_dflash2.py \
    && python3 /opt/glm53/test_glm_eagle3.py \
    && python3 /opt/glm53/test_glm_video_placeholders.py \
    && python3 /opt/glm53/test_suppress_stops.py \
    && python3 /opt/glm53/test_scheduler_decode_floor.py \
    && python3 /opt/glm53/test_hybrid_prefix_hit.py \
    && python3 /opt/glm53/test_xgrammar_termination.py \
    && python3 /opt/glm53/test_cache_reset_endpoint.py \
    && python3 /opt/glm53/test_kpool_tail_slotmap.py

# start.sh's per-start patch sequence (head script order), replayed at build.
# The patches that were already applied above are idempotent, exactly as they are
# when start.sh re-runs them on a container started from the built image.
# GLM53_FINE_GRAINED_APC=1 is upstream's production setting and gates that patch
# at patch time; patch_spinwait_gb10.py is upstream's opt-in (GLM53_SPINWAIT_2MS,
# off in env.example) and is not applied. v1.6.0's production image
# (e3-armc-shm50, per its release notes) also bakes the 50 ms SHM recheck
# (Dockerfile.shm-recheck-layer) and runs with GLM53_PREFIX_ADMIT=1 and
# GLM53_RESIDENT_TAIL=1; those three patches gate at patch time, so they are
# set here, in start.sh's order (shm recheck after kpool tail, prefix admit and
# resident tail last). Every other patch reads its knob at run time from the
# recipe environment.
COPY overlay/patch_apc_per_group_retention.py /opt/glm53/patch_apc_per_group_retention.py
COPY overlay/patch_router_gemm_gb10.py /opt/glm53/patch_router_gemm_gb10.py
COPY overlay/patch_fine_grained_apc.py /opt/glm53/patch_fine_grained_apc.py
COPY overlay/patch_align_floor.py /opt/glm53/patch_align_floor.py
COPY overlay/patch_adaptive_k.py /opt/glm53/patch_adaptive_k.py
COPY overlay/patch_kda_recurrent.py /opt/glm53/patch_kda_recurrent.py
COPY overlay/patch_kv_capacity_log.py /opt/glm53/patch_kv_capacity_log.py
COPY overlay/patch_apc_no_store.py /opt/glm53/patch_apc_no_store.py
COPY overlay/patch_w28_correctness.py /opt/glm53/patch_w28_correctness.py
COPY overlay/patch_indexer_workspace.py /opt/glm53/patch_indexer_workspace.py
COPY overlay/patch_mamba_null_gap_retirement.py /opt/glm53/patch_mamba_null_gap_retirement.py
COPY overlay/patch_kv_merge_assert.py /opt/glm53/patch_kv_merge_assert.py
COPY overlay/patch_shm_recheck.py /opt/glm53/patch_shm_recheck.py
COPY overlay/patch_prefix_admit.py /opt/glm53/patch_prefix_admit.py
COPY overlay/patch_resident_tail.py /opt/glm53/patch_resident_tail.py
RUN set -eux; \
    export GLM53_FINE_GRAINED_APC=1 GLM53_SHM_RECHECK_50MS=1 GLM53_PREFIX_ADMIT=1 GLM53_RESIDENT_TAIL=1; \
    for patch in \
        patch_glm_video_placeholders \
        patch_suppress_stops_in_reasoning \
        patch_scheduler_decode_floor \
        patch_glm5_drafter_group \
        patch_hybrid_prefix_hit \
        patch_apc_per_group_retention \
        patch_xgrammar_termination \
        patch_cache_reset \
        patch_router_gemm_gb10 \
        patch_kpool_tail_slotmap \
        patch_shm_recheck \
        patch_fine_grained_apc \
        patch_align_floor \
        patch_adaptive_k \
        patch_kda_recurrent \
        patch_kv_capacity_log \
        patch_apc_no_store \
        patch_w28_correctness \
        patch_indexer_workspace \
        patch_mamba_null_gap_retirement \
        patch_kv_merge_assert \
        patch_prefix_admit \
        patch_resident_tail; \
    do python3 -S "/opt/glm53/${patch}.py"; done

# Vonk Controller entrypoint: upstream's SSH/docker launcher (start.sh) is not
# used; vllm-wrapper.py binds Controller placement to the same `vllm serve`
# command line, and the unprivileged service account and cache paths follow the
# platform contract. patch_apc_no_store.py leaves some vLLM files root-only
# (0600), which the service account below could not import, so make every
# installed vLLM file world-readable first.
COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY verify-runtime.py /opt/vonk/verify-runtime.py

RUN find /usr/local/lib/python3.12/dist-packages/vllm -type f ! -perm -o=r -exec chmod a+r {} + \
    && python3 /opt/vonk/verify-runtime.py \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache /outputs/cache/triton /outputs/cache/tilelang

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    VLLM_CACHE_ROOT=/outputs/cache \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TILELANG_CACHE_DIR=/outputs/cache/tilelang \
    GLM53_PREFIX_CACHE_SPARSE_MISS_METRIC=1

WORKDIR /state
USER 10001:10001
ENTRYPOINT []
