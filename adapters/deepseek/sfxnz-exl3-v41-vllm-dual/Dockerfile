# sfxnz DeepSeek-V4.1-Flash-1214 EXL3 2.78 bpw for two DGX Sparks (vLLM TP=2), Vonk Forge packaging.
# https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark at ca2e30b137510a5c741672147c8abb3e24a842f8
#
# The build steps below are upstream's docker/Dockerfile verbatim (the image dsv41-flash-exl3-sm121:e23-1214; only the
# two patch COPY sources are prefixed with docker/ because our build context is the adapter directory, and its
# ENTRYPOINT is replaced by ours), followed by a build-time sm_121 scan of the kernels it compiles. The creator
# publishes no image. Upstream's run.sh bind-mounts docker/patch over /opt/dsv41-patch and sitecustomize.py at
# container start; the image already carries both copies, so this recipe bakes the same byte-identical files.
# Base: linux/arm64 image of docker.io/vllm/vllm-openai:deepseekv41-flash-0909, by digest.
FROM docker.io/vllm/vllm-openai@sha256:d84a123255b822fc22508635218000187221794f59c0694c33b0650d1e377d58

LABEL org.opencontainers.image.source="https://github.com/sfxnz/DeepSeek-V4.1-Flash-1214-EXL3-2.78bpw-vLLM-2x-DGX-Spark" \
      org.opencontainers.image.revision="ca2e30b137510a5c741672147c8abb3e24a842f8" \
      org.opencontainers.image.licenses="MIT AND AGPL-3.0" \
      ai.vonkforge.runtime-interface="v1"

COPY docker/patch /opt/dsv41-patch
RUN python3 /opt/dsv41-patch/apply_engram_disk.py \
      --engram /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py \
      --weights /usr/local/lib/python3.12/dist-packages/vllm/model_executor/model_loader/weight_utils.py \
 && python3 /opt/dsv41-patch/apply_engram_prestage.py \
      --engram /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/common/engram.py \
      --model-state /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4_1/nvidia/model_state.py

# Plugin source is cloned at build so the pin is in the RUN line, not a floating latest.
# Native p2b CUDA is parameterized by hidden/inter in 128-wide tiles. The
# host gate used to allow only 4096 x {1024,2048}; widen_p2b_shapes.py also
# allows V4.1 TP=2 5120x1152. coop + dataflow (DSV41_P2B_COOP=1|2; run.sh defaults to 2
# since round 35; unset or 0 runs the SORT=0/1 kernels, byte-identical to canonical-e13's)
# are the k3 round-3 stages that docker/Dockerfile.e14 layers on canonical-e13 as
# canonical-e14 (the round-3 serve arms' review-e14, same image ID). kbits (1017 pack:
# coop/dataflow at K 2/3/4 and K_gu != K_d, expert_bits in the plugin, exl3_moe_kmix) is the
# stage docker/Dockerfile.e15 layers on canonical-e14 as e15-kbits; rows (perf2: the native
# decode MoE for 9..24 rows, p2b_coop_dfw_kernel) is the stage docker/Dockerfile.e16 layers on
# e15-kbits as e16-rows. This file applies the same chain from scratch and builds e16-rows
# (tests/test_widen_p2b_dataflow.py and tests/test_widen_p2b_rows.py keep them in sync).
ARG VLLM_EXL3_REF=d3cfd394920360d69f820d2dc96f8292a9e10283
ARG EXLLAMAV3_REF=5be886578ec80324c2c715269387be2058724b6e
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      git libcusparse-dev-13-0 libcusolver-dev-13-0 \
 && git clone https://github.com/turboderp-org/exllamav3.git /opt/exllamav3 \
 && git -C /opt/exllamav3 checkout "$EXLLAMAV3_REF" \
 && python3 /opt/dsv41-patch/patch_exllamav3_aarch64.py /opt/exllamav3/exllamav3/exllamav3_ext \
 && TORCH_CUDA_ARCH_LIST=12.1a python3 -m pip install --no-build-isolation --no-deps /opt/exllamav3 \
 && python3 -c "import torch, exllamav3, exllamav3_ext; assert hasattr(exllamav3_ext, 'exl3_moe'); print('exllamav3 ok')" \
 && git clone https://github.com/vcruz305/vllm-exl3.git /opt/vllm-exl3 \
 && git -C /opt/vllm-exl3 checkout "$VLLM_EXL3_REF" \
 && python3 /opt/dsv41-patch/fix_vllm_exl3_setup.py /opt/vllm-exl3/setup.py \
 && python3 /opt/dsv41-patch/widen_p2b_shapes.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_mrow.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_cfg1.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_codebook.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_fshift.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_srcsort.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_coop.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_dataflow.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_kbits.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_rows.py /opt/vllm-exl3 \
 && python3 /opt/dsv41-patch/widen_p2b_rmix.py /opt/vllm-exl3 \
 && TORCH_CUDA_ARCH_LIST=12.1a python3 -m pip install --no-build-isolation --no-deps /opt/vllm-exl3 \
 && python3 -c "import torch, vllm_exl3, vllm_exl3_c; so = open(vllm_exl3_c.__file__, 'rb').read(); assert hasattr(vllm_exl3_c, 'p2b_fused_moe'); assert hasattr(vllm_exl3_c, 'p2b_fused_moe_rmix'); assert b'DSV41_P2B_SRC_SORT' in so and b'DSV41_P2B_COOP' in so and b'p2b coop dataflow kernel engaged' in so; assert b'p2b_coop_df_kernelILi23ELi1E' in so and b'p2b_coop_df_kernelILi4ELi1E' in so; assert hasattr(vllm_exl3_c, 'exl3_moe_kmix'); import vllm_exl3.exl3 as e; assert hasattr(e.Exl3Config, 'expert_bits_for_prefix'); assert b'p2b_coop_dfw_kernelILi2ELi1E' in so and b'p2b_coop_dfw_kernelILi23ELi1E' in so and b'p2b coop dataflow wide kernel engaged' in so; assert vllm_exl3_c.P2B_WIDE_ROWS == 32; assert hasattr(e, '_native_moe_wide_rows'); print('vllm_exl3 rows32+rmix cuda ok')" \
 && rm -rf /opt/exllamav3 /opt/vllm-exl3 /var/lib/apt/lists/*

# Tensor-core routed-MoE prefill kernel (perf2 prefill-moe, DSV41_MOE_PREFILL_TC=1): prebuilt into
# /opt/dsv41-moe-prefill-tc/<source hash>/ against the installed ExLlamaV3 headers. The serve mounts docker/patch
# over /opt/dsv41-patch: with the same kernel sources the prebuilt module loads; edited sources compile at first
# use (~1-2 min per rank).
RUN TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/moe_prefill_tc.py \
      --prebuild /opt/dsv41-moe-prefill-tc --arch 121a \
 && python3 -c "import sys, torch; sys.path.insert(0, '/opt/dsv41-patch'); import moe_prefill_tc as m; tag = m.source_tag(); mod = m._load_prebuilt(tag); assert mod is not None and int(mod.ABI) == 1 and hasattr(mod, 'moe_prefill_tc') and hasattr(mod, 'moe_prefill_tc_fp8') and hasattr(mod, 'moe_prefill_tc_fp8_rmix') and hasattr(mod, 'moe_prefill_tc_rmix_split') and hasattr(mod, 'moe_prefill_tc_rmix_stripes'), tag; print('moe_prefill_tc prebuilt ok', tag)" \
 && find /opt/dsv41-moe-prefill-tc -name '*.o' -delete

# Prebuild dense_gemv, dspark_mxfp4_moe, engram_native (O_DIRECT + Linux AIO), direct_loader C++17,
# mla_prefill_fused_f8, mhc_det + dspark_fused_markov cubins, and mhc_prefill cubin.
RUN TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/dense_gemv.py \
      --prebuild /opt/dsv41-dense-gemv --arch 121a \
 && find /opt/dsv41-dense-gemv -name '*.o' -delete \
 && TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/dspark_mxfp4_moe.py \
      prebuild /opt/dsv41-dspark-mxfp4-moe \
 && find /opt/dsv41-dspark-mxfp4-moe -name '*.o' -delete \
 && python3 /opt/dsv41-patch/engram_native_stage.py --prebuild /opt/dsv41-engram-native \
 && python3 /opt/dsv41-patch/startup_fast_load.py --prebuild /opt/dsv41-direct-loader \
 && TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/mla_prefill_fused_f8.py \
      --prebuild /opt/dsv41-mla-fused-f8 --arch 121a \
 && find /opt/dsv41-mla-fused-f8 -name '*.o' -delete \
 && python3 /opt/dsv41-patch/mhc_det_rt.py --prebuild /opt/dsv41-mhc-det --arch sm_121a --src /opt/dsv41-patch/mhc_det.cu \
 && python3 /opt/dsv41-patch/mhc_det_rt.py --prebuild /opt/dsv41-mhc-det --arch sm_121a --src /opt/dsv41-patch/dspark_fused_markov.cu \
 && mkdir -p /opt/dsv41-engram-cg \
 && nvcc -O3 -std=c++20 -gencode=arch=compute_121a,code=sm_121a --cubin /opt/dsv41-patch/engram_cg_wait.cu -o /opt/dsv41-engram-cg/engram_cg_wait.cubin \
 && python3 -c "import sys; sys.path.insert(0, '/opt/dsv41-patch'); from pathlib import Path; import mhc_prefill as m; m.prebuild_cubin(Path('/opt/dsv41-mhc-prefill'), 'sm_121a')"

# Ours: the kit compiles its two newest kernels (MXFP6/MXFP4 dense layers, CUDA router) on the first start of each Spark.
# Prebuild them where the kit's own loaders look first, so the first start does not compile them and the scan below covers them.
RUN TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 /opt/dsv41-patch/dense_gemv_mxfp6.py \
      --prebuild /opt/dsv41-dense-gemv-mxfp6 --arch 121a \
 && TORCH_CUDA_ARCH_LIST=12.1a MAX_JOBS=4 python3 -c "import sys; sys.path.insert(0, '/opt/dsv41-patch'); import router_gemv as r; tag = r.cuda_source_tag(); r.build_cuda_ext(r.CUDA_PREBUILT_ROOT + '/' + tag, r.CUDA_MODULE_PREFIX + tag, arch='121a', verbose=True)" \
 && find /opt/dsv41-dense-gemv-mxfp6 /opt/dsv41-router-gemv-cuda -name '*.o' -delete

# Build-time sm_121 kernel scan (scan-sm121.py: cubins sm_121[af] / sm_120[f], PTX not arch-specific and <= 121, or
# sm_121a; every file with device code needs a loadable image; each file's listing is echoed). Covered: the two
# extension modules compiled above (the vllm-exl3 plugin and ExLlamaV3, built with TORCH_CUDA_ARCH_LIST=12.1a) and the
# prebuilt tensor-core MoE prefill, dense GEMV, MXFP6 dense GEMV, CUDA router, DSpark MXFP4 MoE and fused MLA prefill FP8 modules. Not covered: the mHC
# det, DSpark fused Markov and mHC prefill cubins, which NVRTC compiles above for --gpu-architecture=sm_121a only, and the Engram CUDA-graph wait cubin, which nvcc compiles above for sm_121a only (the
# native Engram and direct-loader modules are host code), and the base image's own libraries.
COPY scan-sm121.py /opt/scan-sm121.py
RUN export PATH="$PATH:/usr/local/cuda/bin" \
 && python3 /opt/scan-sm121.py \
      --require "$(python3 -c "import importlib.util as u; print(u.find_spec('vllm_exl3_c').origin)")" \
      --require "$(python3 -c "import importlib.util as u; print(u.find_spec('exllamav3_ext').origin)")" \
      $(find /opt/dsv41-moe-prefill-tc /opt/dsv41-dense-gemv /opt/dsv41-dense-gemv-mxfp6 /opt/dsv41-router-gemv-cuda /opt/dsv41-dspark-mxfp4-moe /opt/dsv41-mla-fused-f8 -name '*.so') \
 && rm /opt/scan-sm121.py

ENV VLLM_PLUGINS=vllm_exl3
ENV VLLM_EXL3_MOE_KERNEL=native
ENV DSV41_ENGRAM_DISK=1
COPY docker/patch/sitecustomize.py /usr/lib/python3.12/sitecustomize.py
# E10: (16,64) tiles for decode-sized m in the flashinfer b12x dense GEMM
# (2x CTAs at n<=8192; no K-split exists in that kernel), and a boot log of
# the o_proj wo_a runtime dtype (pack stores F8; loader hands over bf16 ->
# torch.bmm -> sm_80 WMMA, the next decode target).
RUN python3 /opt/dsv41-patch/widen_b12x_smalls.py /usr/local/lib/python3.12/dist-packages/flashinfer/gemm/kernels/dense_blockscaled_gemm_sm120_b12x.py \
 && python3 /opt/dsv41-patch/probe_wo_a.py /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/ops/o_proj.py \
 && python3 /opt/dsv41-patch/fix_o_proj_woa_fp8.py /usr/local/lib/python3.12/dist-packages/vllm/models/deepseek_v4/nvidia/ops/o_proj.py
# NOTE: the optional `pip install b12x` extra is deliberately NOT installed:
# with the package present, vLLM routes dense MXFP8 projections through the
# b12x package kernels and prose decode measured 5-9% slower than the
# flashinfer cute-dsl path at equal acceptance (2026-09-19 A/B, two 5-run
# batches per image). Revisit only with a proper kernel-level A/B.
# run.sh warns when IMAGE lacks this label (e.g. a stale local :latest).
LABEL dsv41.recipe.patches="shapes,mrow,cfg1,codebook,fshift,srcsort,coop,dataflow,kbits,rows32,b12x_smalls,fix_o_proj_woa_fp8,woa_prepack,moe_prefill_tc_fp8,dense_gemv_prebuilt,engram_native_aio_t24,mhc_det_t32,mhc_prefill_mega,engram_eager_safe,odirect_coload,lazy_sitecustomize,dualrail_nccl_split,dspark_mxfp4_moe,dspark_per_batch_draft,dspark_tau_matrix,engram_async_c0,engram_tokmap_cache,apiserver_prewarm,post_load_trim,perf7_w1,perf7_w2,startup_fast_load,startup_kv_planner_fast,startup_boot_cache,startup_zygote,direct_loader_cpp,uma_headless_exec,vision_rank0_only,vision_lazy_load,nvme_kv_odirect,dense_gemv_m32,dspark_fast_draft,dspark_markov_splitk,dspark_block2,mhc_det_post_li,sam_draft_ext,prefill_mxfp8_cudnn,prefill_mxfp8_prewarm,mla_prefill_fused_f8,engram_wkv_collapse,prefill_dspark_slice,moe_prefill_fuse_shared,ttft_early_token0,per_expert_rmix_k,moe_prefill_3bucket,pool_loader,lmhead_online_mxfp8,engram_cg_overlap,nccl_2312_twin,uma_rank_env"
# Build provenance (docker build --build-arg DSV41_GIT_REV=$(git rev-parse HEAD)
#   --build-arg DSV41_TREE_DIFF=$(git diff HEAD --binary -- docker | sha256sum | cut -c1-64)).
ARG DSV41_GIT_REV=unknown
ARG DSV41_TREE_DIFF=unknown
LABEL dsv41.recipe.git_rev="$DSV41_GIT_REV" dsv41.recipe.tree_diff_sha256="$DSV41_TREE_DIFF"

# Vonk Controller entrypoint: binds the placement rendezvous to vLLM's
# multi-node arguments and maps the recipe switches upstream run.sh handles in
# shell (SPEC=none, ENFORCE_EAGER=1, LANGUAGE_MODEL_ONLY=1). Upstream's
# SSH/docker launcher (run.sh) and its API gateway container are not used.
COPY --chmod=0755 dsv41-vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY LICENSE /opt/vonk/LICENSE.upstream
COPY NOTICE /opt/vonk/NOTICE.upstream
COPY LICENSES /opt/vonk/LICENSES.upstream

# Caps the size of a web-link image vLLM downloads for a request.
COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

# Upstream's sitecustomize.py rewrites vLLM sources at interpreter start
# (idempotent: it writes only when the text changes). The Vonk container root is
# read-only and runs unprivileged, so apply the default rewrites once at build;
# at run time they report "already applied". The environment is upstream run.sh's
# FORWARD_ENVS default set. Failures here only print (DSV41_PATCH_STRICT is unset), exactly as
# in upstream's own docker build steps.
RUN env \
        VLLM_EXL3_MOE_KERNEL=native \
        DSV41_ENGRAM_DISK=1 \
        LANGUAGE_MODEL_ONLY=0 \
        MM_ENCODER_TP_MODE=data \
        DSV41_IMAGE_16BIT_GRAY=1 \
        DSV41_DSPARK_MARKOV_SCALE=1 \
        DSV41_STEP_CENSUS=0 \
        DSV41_INDEX_TOPK=0 \
        DSV41_MHC_DECODE_SPLITS=0 \
        DSV41_MHC_DET_SPLITS=16 \
        DSV41_MHC_DET_OVERLAP=1 \
        DSV41_ENGRAM_CACHE=0 \
        DSV41_ENGRAM_CENSUS=1 \
        DSV41_ENGRAM_FAST_STAGE=1 \
        DSV41_ENGRAM_STAGE_THREADS=16 \
        DSV41_ENGRAM_PREFETCH=1 \
        DSV41_ENGRAM_PF_DUMP=0 \
        DSV41_ENGRAM_PREFETCH_DEBUG=0 \
        DSV41_ENGRAM_CPU_HASH=0 \
        DSV41_ENGRAM_GATHER_V2=1 \
        DSV41_ENGRAM_WILLNEED=1 \
        DSV41_ENGRAM_WILLNEED_MIN_ROWS=512 \
        DSV41_ENGRAM_DEFER=0 \
        DSV41_ENGRAM_NATIVE_STAGE=1 \
        DSV41_ENGRAM_NATIVE_MAX_TOKENS=32 \
        DSV41_ENGRAM_NATIVE_POLL=0 \
        DSV41_ENGRAM_EARLY_HASH=1 \
        DSV41_ENGRAM_PREFILL_AHEAD=1 \
        DSV41_ENGRAM_PREFILL_DIRECT=1 \
        DSV41_ENGRAM_ASYNC_CHUNK0=1 \
        DSV41_ATTN_T2R_DEDUP=1 \
        DSV41_MOE_PREP_FUSED=1 \
        DSV41_MOE_PREFILL_TC=1 \
        DSV41_MOE_PREFILL_BF16_OUT=1 \
        DSV41_MOE_PREFILL_FP8=1 \
        DSV41_MOE_PREFILL_RV17=1 \
        DSV41_MOE_PREFILL_GU128=2 \
        DSV41_DENSE_MXFP6=1 \
        DSV41_DENSE_MXFP6_FREE_FP8=1 \
        DSV41_DRAFT_MXFP4=1 \
        DSV41_PREFILL_RS2=1 \
        DSV41_PREFILL_RS2_MIN_ROWS=1024 \
        DSV41_PREFILL_RS2_FP8_AG=1 \
        DSV41_PREFILL_FAST_PAD=1 \
        DSV41_PREFILL_CUDNN_SUBTILE=1 \
        DSV41_INDEXER_GROUPED_SPLITS=0 \
        DSV41_UMA_SOFT_GIB=3 \
        DSV41_RMIX_REQUIRED=1 \
        DSV41_MOE_RMIX_FIXED=0 \
        DSV41_MOE_RMIX_FP16_DN=0 \
        DSV41_MHC_PREFILL_FUSED=1 \
        DSV41_CANDIDATE_MASK_BOUNDED=1 \
        DSV41_INDEXER_WP_GEMV=1 \
        DSV41_SWA_META_FUSED=1 \
        DSV41_SWA_META_BATCHED=1 \
        DSV41_KV_PACKED_GROUPS=1 \
        DSV41_DECODER_REPLAY_ROWS=2670 \
        DSV41_PREFIX_END_FALLBACK=1 \
        DSV41_PREFIX_REPLY_RETAIN=1 \
        DSV41_SCHED_PREFILL_CAP=2048 \
        DSV41_SCHED_DECODE_STEPS=1 \
        DSV41_SCHED_FAIR_PREFILL=0 \
        DSV41_ENGRAM_WKV_TP=1 \
        DSV41_ROUTER_GEMV=1 \
        DSV41_ROUTER_GEMV_CUDA=1 \
        DSV41_MAIN_PROJ_OVERLAP=0 \
        DSV41_LOAD_PF_G8=0 \
        DSV41_STREAM_FEED=1 \
        DSV41_MHC_NO_DEEPGEMM=0 \
        DSV41_DSPARK_DRAFT_TOPK=0 \
        DSV41_DSPARK_SPARSE_MARKOV=1 \
        DSV41_DSPARK_SPARSE_MARKOV_TOPK=1024 \
        DSV41_WOA_PREPACK=1 \
        DSV41_DSPARK_TAIL_NGRAM=0 \
        DSV41_DSPARK_TAIL_NGRAM_POS=3 \
        DSV41_DSPARK_REFINE_PASS=0 \
        DSV41_DSPARK_CONF_GATE=0 \
        DSV41_DSPARK_ADAPTIVE=1 \
        DSV41_DSPARK_MXFP4_GEMV=1 \
        DSV41_DSPARK_MXFP4_GEMV_VERIFY=1 \
        DSV41_DSPARK_PER_BATCH_DRAFT=1 \
        DSV41_MLA_IO_WARPS=0 \
        DSV41_MLA_CHUNKS_PER_BLOCK=0 \
        DSV41_DENSE_DG_SMALLM=0 \
        DSV41_DENSE_GEMV=1 \
        DSV41_LMHEAD_MXFP8=1 \
        DSV41_ENGRAM_CG_OVERLAP=1 \
        DSV41_DROP_PAGE_CACHE=1 \
        DSV41_INDEXER_PREFILL_FACTOR=1 \
        DSV41_INDEXER_EXPANDED_TABLE_LAZY=1 \
        DSV41_PREFILL_EMPTY_CACHE_TOKENS=8192 \
        DSV41_PREFILL_EMPTY_CACHE_MEMAVAIL_GIB=4 \
        DSV41_PREFILL_EMPTY_CACHE_HOLD=1 \
        DSV41_PREFILL_EMPTY_CACHE_FLOOR_GIB=3 \
        DSV41_PREFILL_EMPTY_CACHE_GROWTH_MIB=1024 \
        DSV41_PREFILL_EMPTY_CACHE_COUNT_PCP=1 \
        DSV41_PREFILL_MEM_LOG=0 \
        DSV41_PREFILL_MEM_PROBE=0 \
        DSV41_FAT_SCRATCH_SHARED=1 \
        DSV41_MODEL_LOOP_RELEASE=1 \
        DSV41_ATTN_OUT_DEFER=1 \
        DSV41_ENGRAM_POST_INPLACE=1 \
        DSV41_ENGRAM_WKV_ROWS=0 \
        VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=256 \
        VLLM_MAX_STOP_STRINGS=16 \
        DSV41_P2B_COOP=2 \
        DSV41_ALLOW_CUDA_GRAPHS=1 \
        VLLM_USE_BREAKABLE_CUDAGRAPH=1 \
        VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN=256 \
        DSV41_NCCL_EAGER_TWIN=1 \
        DSV41_NCCL_GRAPH_MAX_CTAS=4 \
        DSV41_PM_QOS_US=20 \
        DSV41_AR_L2_PREFETCH=0 \
        NCCL_MAX_NCHANNELS=8 \
        NCCL_BUFFSIZE=1048576 \
        NCCL_LL128_BUFFSIZE=262144 \
        NCCL_PROTO=^LL128 \
        NCCL_CROSS_NIC=0 \
        DSV41_JIT_CACHE_DIR=/outputs/cache/dsv41-jit \
        DSV41_ODIRECT_LOAD=1 \
        KV_CACHE_MEMORY=3758096384 \
        DSV41_KV_PREALLOC_BYTES=3758096384 \
        DSV41_KV_PACED_ZERO=0 \
        DSV41_ODIRECT_COLOAD=1 \
        DSV41_ENGRAM_TOKMAP_CACHE=1 \
        DSV41_APISERVER_PREWARM=1 \
        DSV41_POST_LOAD_TRIM=1 \
        DSV41_FAST_LOAD=1 \
        DSV41_FAST_KV_PLANNER=1 \
        DSV41_BOOT_SELFTEST_CACHE=1 \
        DSV41_HEADLESS_INPROC=1 \
        DSV41_STARTUP_TP_GUARD=0 \
        DSV41_POST_CAPTURE_TRIM=1 \
        DSV41_VISION_RANK0_ONLY=0 \
        DSV41_VISION_LAZY_LOAD=1 \
        DSV41_VISION_NO_PAD=1 \
        DSV41_VISION_STREAM_BLOCKS=0 \
        DSV41_UMA_POOL_PACING=0 \
        DSV41_ROUTE_TRAFFIC=0 \
        DSV41_DSPARK_ROUTE_AUDIT=0 \
        DSV41_DSPARK_RESIDENT=0 \
        DSV41_ENGRAM_DECODE_DIRECT=0 \
        DSV41_POST_LOAD_PINNED_TRIM=0 \
        DSV41_DSPARK_ANCHOR_ONLY_TAU=0 \
        DSV41_HEAD_INPROC=1 \
        DSV41_API_INPROC=1 \
        DSV41_DSPARK_DEFER_VOCAB=0 \
        DSV41_ASYM_EMBED=0 \
        DSV41_ROPE_RUNTIME=0 \
        DSV41_PRIORITY_GRAPHS=0 \
        DSV41_GRAPH_CONCURRENCY=1-4 \
        DSV41_CED_WAVEFRONT=0 \
        DSV41_DSPARK_TIER_FAST=0 \
        DSV41_STARTUP_ZYGOTE=0 \
        DSV41_DIRECT_LOADER=1 \
        DSV41_NVME_KV_OFFLOAD=0 \
        DSV41_NVME_KV_DIR=/outputs/cache/dsv41-kv-slabs \
        DSV41_NVME_KV_MAX_GB=64 \
        DSV41_PREFILL_MXFP8_CUDNN=1 \
        DSV41_PREFILL_WOA_CUDNN=1 \
        DSV41_PREFILL_MXFP8_CUDNN_MIN_M=512 \
        DSV41_PREFILL_MXFP8_PREWARM=1 \
        DSV41_MLA_PREFILL_FUSED_F8=1 \
        DSV41_MLA_PREFILL_F8_FAST=1 \
        DSV41_ENGRAM_WKV_COLLAPSE=1 \
        DSV41_PREFILL_DSPARK_SLICE=1 \
        DSV41_PREFILL_DSPARK_SLICE_MIN_TOKENS=256 \
        DSV41_MOE_PREFILL_FUSE_SHARED=1 \
        DSV41_ENGRAM_NATIVE_SHORT_DIRECT=1 \
        DSV41_TTFT_EARLY_TOKEN0=1 \
        DSV41_DSPARK_LOCAL_TOPK=512 \
        DSV41_DSPARK_WKV_SLICE=1 \
        DSV41_DSPARK_FUSED_MARKOV=1 \
        DSV41_DSPARK_MARKOV_PARTS=16 \
        DSV41_DSPARK_BLOCK2=1 \
        DSV41_DSPARK_BLOCK2_TAU_B1=0.80 \
        DSV41_DSPARK_BLOCK2_TAU_B2_TOK=0.0 \
        DSV41_DSPARK_BLOCK2_ENTER_STREAK=2 \
        DSV41_DSPARK_BLOCK2_EXIT_MISSES=1 \
        DSV41_DSPARK_BLOCK2_ZERO_BACKOFF=2 \
        DSV41_DSPARK_BLOCK2_COOLDOWN=4 \
        DSV41_DSPARK_BLOCK2_DEPTH_BY_BATCH=1-2:4 \
        DSV41_MOE_PREP_FUSE_REMAP=1 \
        DSV41_MHC_DET_FUSE_POST_LI=1 \
        DSV41_SAM_DRAFT_EXT=0 \
        DSV41_SAM_MAX_EXTRA=10 \
        DSV41_SAM_MIN_MATCH=4 \
        DSV41_SAM_SPEC_FACTOR=1.0 \
        DSV41_SAM_PATTERN_WIN=32 \
        DSV41_SAM_HYSTERESIS_MISS=3 \
        DSV41_SAM_COOLDOWN_STEPS=2 \
        python3 -c "pass" \
 && chmod -R a+rX /opt/dsv41-patch \
 && install --directory --mode=0755 /outputs \
 && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
 && chown -R 10001:10001 /outputs /opt/vonk \
 && install -d /cache && ln -s /outputs/cache /cache/jit

ENV VLLM_NO_USAGE_STATS=1 \
    VLLM_ENGINE_READY_TIMEOUT_S=3600

WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
