#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build all patched files from YOUR copy of the vLLM image and YOUR copy of the model's chat template.

apply.py --src DIR --template chat_template.jinja --out DIR [--diff FILE]

Every replacement must match exactly once, otherwise the script stops: a different image means different code.
"""
import argparse, difflib, os, shutil, sys

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", required=True)
ap.add_argument("--template", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--diff")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
ENGRAM = "models/hy_v4_flash/common/engram.py"
DIFF = []


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return f.read()


def write(rel, text):
    p = os.path.join(a.out, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def sub(rel, pairs, append=""):
    old = s = read(os.path.join(a.src, rel))
    for before, after in pairs:
        if s.count(before) != 1:
            sys.exit(
                f"{rel}: expected exactly 1 match, found {s.count(before)}, for: {before[:70]!r}\n"
                "This is not the image version these patches were made for (see IMAGE in scripts/common.sh)."
            )
        s = s.replace(before, after)
    s += append
    compile(s, rel, "exec")
    write(rel, s)
    DIFF.extend(difflib.unified_diff(old.splitlines(True), s.splitlines(True), "a/vllm/" + rel, "b/vllm/" + rel))


if os.path.realpath(a.out) == os.path.realpath(a.src):
    sys.exit("--out must not be --src")
if os.path.isdir(a.out) and os.listdir(a.out) and not os.path.exists(os.path.join(a.out, "config/engram.py")):
    sys.exit(f"{a.out} is not empty and was not made by this script")
shutil.rmtree(a.out, ignore_errors=True)

# 1. config/engram.py: let the Flash model use disk_offload
sub(
    "config/engram.py",
    [
        (
            'for option in ("dp_shared_memory", "embedding_across_dp", "disk_offload"):',
            'for option in ("dp_shared_memory", "embedding_across_dp"):',
        ),
        (
            'if field != "ple_layer_ids" or not (',
            'if (\n                field != "ple_layer_ids"\n                and model_config.architecture not in _FLASH_ENGRAM_ARCHITECTURES\n            ) or not (',
        ),
    ],
)

# 2. models/hy_v4_flash/common/engram.py: disk table + disk scales + FULL CUDA graph static buffer read
ENGRAM_TAIL = """

def stage_disk_lookups(engrams, hashes, dtype) -> None:
    \"\"\"One GPU->CPU sync, one pooled disk pass, then stage every layer.\"\"\"
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    locals_ = [e.multi_head_embedding for e in engrams]
    with gpu_sync_allowed():
        cpu = hashes.to("cpu").numpy()
        staged = fetch(
            [m.disk_table for m in locals_],
            [cpu[i][:, m.head_start : m.head_end] for i, m in enumerate(locals_)],
            [m.vocab_start for m in locals_],
            [m.vocab_end for m in locals_],
        )
        for engram, (rows, scales, compact) in zip(engrams, staged):
            engram.stage_rows(rows, scales, compact, dtype)
"""

sub(
    ENGRAM,
    [
        (
            "from vllm.utils.platform_utils import is_uva_available",
            "from vllm.models.hy_v4_flash.common.engram_disk import FlashDiskTable, fetch\nfrom vllm.utils.platform_utils import is_uva_available",
        ),
        (
            "def __init__(self, sizes, dim, dtype, cpu_offload):\n        super().__init__()",
            "def __init__(self, sizes, dim, dtype, cpu_offload, disk_offload=False):\n        super().__init__()\n        self.disk_table = FlashDiskTable() if disk_offload else None\n        cpu_offload = cpu_offload and not disk_offload",
        ),
        (
            "        elif self.embedding.weight.numel() and not self.fp8:",
            "        elif self.disk_table is None and self.embedding.weight.numel() and not self.fp8:",
        ),
        (
            "        if parameter.numel() == 0:\n            parameter.data = torch.empty(",
            "        if self.disk_table is not None:\n            self.disk_table.bind(is_weight, value[self.vocab_start : self.vocab_end])\n        elif parameter.numel() == 0:\n            parameter.data = torch.empty(",
        ),
        (
            "        default_weight_loader(parameter, value[self.vocab_start : self.vocab_end])\n",
            "        if self.disk_table is None:\n            default_weight_loader(parameter, value[self.vocab_start : self.vocab_end])\n",
        ),
        (
            "            storage.disk_offload\n            or storage.embedding_across_dp",
            "            storage.embedding_across_dp",
        ),
        (
            '"DP sharing, cross-DP sharding and disk offload are unsupported"',
            '"DP sharing and cross-DP sharding are unsupported"',
        ),
        (
            "sizes, layout.head_dim, dtype, storage.cpu_offload\n",
            "sizes, layout.head_dim, dtype, storage.cpu_offload, storage.disk_offload\n",
        ),
        (
            "    def forward(self, hidden, hashes):\n        local = self.multi_head_embedding\n        if self._prefetch_stream is None or self._prefetched_tokens != hashes.shape[0]:",
            """    def stage_rows(self, rows, scales, compact, dtype) -> None:
        \"\"\"Upload rows already read from disk and fill the prefetch buffer.\"\"\"
        n = compact.shape[0]
        out = self._prefetched_lookup
        if n > out.shape[0] or dtype != out.dtype:
            raise ValueError("Engram disk batch exceeds the prefetch buffer")
        dev = out.device
        lookup_norm(
            rows.to(dev),
            scales.to(dev) if scales is not None else None,
            compact.to(dev),
            0,
            rows.shape[0],
            self.lookup_norm_weight,
            dtype,
            out=out[:n],
        )
        self._prefetch_done.record(torch.cuda.current_stream(dev))
        self._prefetched_tokens = n

    def forward(self, hidden, hashes):
        local = self.multi_head_embedding
        if local.disk_table is not None and torch.cuda.is_current_stream_capturing():
            x = self._prefetched_lookup[:hashes.shape[0]]
        elif self._prefetch_stream is None or self._prefetched_tokens != hashes.shape[0]:
            if local.disk_table is not None:
                raise RuntimeError("Engram rows were not staged from disk")""",
        ),
        (
            "        else:\n            x = self._wait_for_lookup(hashes.shape[0])",
            "        elif local.disk_table is not None:\n            x = self._prefetched_lookup[:hashes.shape[0]]\n            self._prefetched_tokens = -1\n        else:\n            x = self._wait_for_lookup(hashes.shape[0])",
        ),
    ],
    append=ENGRAM_TAIL,
)

# 3. models/hy_v4_flash/common/model.py: pooled disk prefetch + FULL CUDA graph pre-graph helper
sub(
    "models/hy_v4_flash/common/model.py",
    [
        (
            "from .engram import FlashEngram, FlashNgramHashState, loads_dummy_weights",
            "from .engram import (\n    FlashEngram,\n    FlashNgramHashState,\n    loads_dummy_weights,\n    stage_disk_lookups,\n)",
        ),
        (
            "                if engram_config.cpu_offload\n                else None",
            "                if engram_config.cpu_offload or engram_config.disk_offload\n                else None",
        ),
        (
            "    def prepare_engram_lookups(self, hashes: torch.Tensor, dtype: torch.dtype) -> None:\n        stream = self.engram_prefetch_stream\n        assert stream is not None",
            """    def prepare_engram_lookups(self, hashes: torch.Tensor, dtype: torch.dtype) -> None:
        stream = self.engram_prefetch_stream
        assert stream is not None
        picked = [
            (i, self.layers[layer_id - 1].engram_layer)
            for i, layer_id in enumerate(self.config.engram_layer_ids)
            if layer_id in self.local_engram_layer_ids
        ]
        if picked and picked[0][1].multi_head_embedding.disk_table is not None:
            if torch.cuda.is_current_stream_capturing():
                return
            if picked[0][1]._prefetched_tokens == hashes.shape[1]:
                return
            index = [i for i, _ in picked]
            rows = hashes if len(index) == hashes.shape[0] else hashes[index]
            stage_disk_lookups([e for _, e in picked], rows, dtype)
            return""",
        ),
        (
            "class HYV4FlashForCausalLMMixin(",
            """    def prefetch_engram_disk_for_graph(self, input_ids: torch.Tensor, lookback_token_ids, dtype: torch.dtype) -> None:
        picked = [
            (i, self.layers[layer_id - 1].engram_layer)
            for i, layer_id in enumerate(self.config.engram_layer_ids)
            if layer_id in self.local_engram_layer_ids
        ]
        if not (picked and picked[0][1].multi_head_embedding.disk_table is not None):
            return
        hashes = input_ids.new_empty(
            (len(self.config.engram_layer_ids), input_ids.numel(), self.engram_hash.offsets.shape[1]),
            dtype=torch.int32,
        )
        self.engram_hash.prepare_hashes_with_output(
            input_ids,
            lookback_token_ids,
            self.engram_metadata_layer,
            hashes,
        )
        index = [i for i, _ in picked]
        rows = hashes if len(index) == hashes.shape[0] else hashes[index]
        stage_disk_lookups([e for _, e in picked], rows, dtype)


class HYV4FlashForCausalLMMixin(""",
        ),
    ],
)

# 4. v1/worker/gpu/model_runner.py: prefetch Engram disk rows before FULL CUDA graph replay
sub(
    "v1/worker/gpu/model_runner.py",
    [
        (
            """            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)""",
            """            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            lm = self.model.get_language_model() if hasattr(self.model, "get_language_model") else self.model
            bb = getattr(lm, "model", None)
            if bb is not None and getattr(bb, "engram_hash", None) is not None and getattr(bb, "engram_prefetch_stream", None) is not None:
                with set_forward_context(
                    attn_metadata,
                    self.vllm_config,
                    num_tokens=batch_desc.num_tokens,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                ):
                    bb.prefetch_engram_disk_for_graph(
                        model_inputs["input_ids"][:batch_desc.num_tokens],
                        model_inputs.get("lookback_token_ids"),
                        self.vllm_config.model_config.dtype,
                    )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)""",
        ),
    ],
)

# 5. models/hy_v4/dfly_config.py: clear inherited NVFP4 tag on BF16 DFly drafter
sub(
    "models/hy_v4/dfly_config.py",
    [
        (
            "            # ModelOpt NVFP4 target; its exclude list keeps the draft layers BF16\n            pass",
            "            # ModelOpt NVFP4 target; its exclude list keeps the draft layers BF16\n            draft.quantization = None\n            for c in (draft.hf_config, draft.hf_text_config):\n                if getattr(c, 'quantization_config', None) is not None:\n                    c.quantization_config = None",
        ),
    ],
)

# 6. models/hy_v4/common/dfly_speculator.py: allow quantized shared lm_head + opt-in DFly online quant
sub(
    "models/hy_v4/common/dfly_speculator.py",
    [
        (
            """        config = self._draft_vllm_config
        config.quant_config = VllmConfig.get_quantization_config(
            self.draft_model_config, get_draft_load_config(config)
        )""",
            """        import os
        config = self._draft_vllm_config
        config.quant_config = VllmConfig.get_quantization_config(
            self.draft_model_config, get_draft_load_config(config)
        )
        if config.quant_config is None and os.environ.get("HY41_QUANT_DFLY", "0") == "1":
            tq = self.vllm_config.quant_config
            oq = getattr(tq, "online_quantization_config", None)
            if oq is not None:
                config.quant_config = oq""",
        ),
        (
            """        if draft.model.embed_tokens.weight.dtype != self.dtype or (
            not draft.has_own_lm_head and head.weight.dtype != self.dtype
        ):
            raise ValueError("DFly requires BF16 shared embedding and LM head weights")""",
            """        if draft.model.embed_tokens.weight.dtype != self.dtype:
            raise ValueError("DFly requires BF16 shared embedding weights")""",
        ),
    ],
)

# 7. models/hy_v4/nvidia/dfly.py: allow online-quantized BF16 draft weights without pre-saved scales
sub(
    "models/hy_v4/nvidia/dfly.py",
    [
        (
            """                    if weight.dtype != required[name]:
                        raise ValueError(
                            f"DFly weight {name} requires {required[name]}, "
                            f"got {weight.dtype}"
                        )""",
            """                    if weight.dtype != required[name] and not (
                        weight.dtype == torch.bfloat16
                        and self.model.quant_config is not None
                        and type(self.model.quant_config).__name__ == "OnlineQuantizationConfig"
                    ):
                        raise ValueError(
                            f"DFly weight {name} requires {required[name]}, "
                            f"got {weight.dtype}"
                        )""",
        ),
        (
            """            missing = required.keys() - seen - {"embed_tokens.weight"} - optional
            if missing:""",
            """            missing = required.keys() - seen - {"embed_tokens.weight"} - optional
            if self.model.quant_config is not None and type(self.model.quant_config).__name__ == "OnlineQuantizationConfig":
                missing = {k for k in missing if not k.endswith((".weight_scale", ".weight_scale_inv", ".weight_zero_point"))}
            if missing:""",
        ),
    ],
)

# 8. model_executor/layers/logits_processor.py: support quantized lm_head with head_dtype=fp32
sub(
    "model_executor/layers/logits_processor.py",
    [
        (
            """        if not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ):
            raise ValueError(
                "A head_dtype different from the model dtype is only "
                "supported for an unquantized lm_head."
            )""",
            """        if not isinstance(
            lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
        ):
            logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
            return logits.to(self.head_dtype)""",
        ),
    ],
)

# 9. model_executor/layers/quantization/online/base.py: allow int4_per_group_32_asym on LinearBase layers
sub(
    "model_executor/layers/quantization/online/base.py",
    [
        (
            """        if issubclass(cls, OnlineLMHeadMethodBase) and not issubclass(
            layer_cls, ParallelLMHead
        ):
            raise ValueError(""",
            """        if False and issubclass(cls, OnlineLMHeadMethodBase) and not issubclass(
            layer_cls, ParallelLMHead
        ):
            raise ValueError(""",
        ),
    ],
)

# 10. model_executor/layers/quantization/online/mxfp8.py: allow MXFP8 on lm_head if requested
sub(
    "model_executor/layers/quantization/online/mxfp8.py",
    [
        (
            "class Mxfp8OnlineLinearMethod(OnlineLinearBase):",
            "class Mxfp8OnlineLinearMethod(OnlineLinearBase):\n    supports_lm_head = True",
        ),
    ],
)

# 11. model_executor/layers/quantization/online/int4.py: vectorized MSE-optimal per-group range shrinking
sub(
    "model_executor/layers/quantization/online/int4.py",
    [
        (
            """    # Round against the stored scale, so the codes match what the kernel
    # dequantizes.
    scale = (
        ((w_max - w_min) / _UINT4_MAX)
        .clamp(min=torch.finfo(weight.dtype).tiny)
        .to(weight.dtype)
    )
    scale_f = scale.float()
    zero_point = (-w_min / scale_f).round().clamp(0, _UINT4_MAX)
    codes = ((groups / scale_f.unsqueeze(-1)).round() + zero_point.unsqueeze(-1)).clamp(
        0, _UINT4_MAX
    )
    return codes.to(torch.uint8).view(n, k), scale, zero_point.to(torch.uint8)""",
            """    import os
    tiny = torch.finfo(weight.dtype).tiny
    if os.environ.get("HY41_INT4_MSE_CLIP", "1").lower() in ("0", "false", "no"):
        scale = ((w_max - w_min) / _UINT4_MAX).clamp(min=tiny).to(weight.dtype)
        scale_f = scale.float()
        zero_point = (-w_min / scale_f).round().clamp(0, _UINT4_MAX)
        codes = (
            (groups / scale_f.unsqueeze(-1)).round() + zero_point.unsqueeze(-1)
        ).clamp(0, _UINT4_MAX)
        return codes.to(torch.uint8).view(n, k), scale, zero_point.to(torch.uint8)

    # MSE-optimal per-group range shrinking: slashes outlier-driven error at zero runtime cost.
    best_err = best_scale = best_zp = best_codes = None
    for shrink in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76):
        lo = w_min * shrink
        hi = w_max * shrink
        scale = ((hi - lo) / _UINT4_MAX).clamp(min=tiny).to(weight.dtype)
        scale_f = scale.float()
        zp = (-lo / scale_f).round().clamp(0, _UINT4_MAX)
        codes = ((groups / scale_f.unsqueeze(-1)).round() + zp.unsqueeze(-1)).clamp(
            0, _UINT4_MAX
        )
        deq = (codes - zp.unsqueeze(-1)) * scale_f.unsqueeze(-1)
        err = (groups - deq).square().sum(dim=-1)
        if best_err is None:
            best_err, best_scale, best_zp, best_codes = err, scale, zp, codes
        else:
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, scale, best_scale)
            best_zp = torch.where(better, zp, best_zp)
            best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
    return (
        best_codes.to(torch.uint8).view(n, k),
        best_scale,
        best_zp.to(torch.uint8),
    )""",
        ),
    ],
)

# 12. Helper files + chat template
for name in ("engram_disk.py", "rowread.c"):
    write(f"models/hy_v4_flash/common/{name}", read(os.path.join(HERE, name)))

t = read(a.template)
if not (t.startswith("{") and "reasoning_effort not in ['no_think', 'high']" in t):
    sys.exit(f"{a.template}: not the chat template this patch was made for")
pre="{%- if reasoning_effort is defined and reasoning_effort in ['none','minimal','low'] %}{%- set reasoning_effort = 'no_think' %}{%- elif reasoning_effort is defined and reasoning_effort in ['medium','xhigh','max'] %}{%- set reasoning_effort = 'high' %}{%- endif %}\n"
write("chat_template.jinja", pre + t)

if a.diff:
    with open(a.diff, "w", encoding="utf-8", newline="") as f:
        f.writelines(DIFF)
