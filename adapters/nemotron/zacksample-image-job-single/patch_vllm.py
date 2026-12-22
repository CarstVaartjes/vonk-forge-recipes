"""Local patches to the venv's vLLM 0.21 for nemotron-image (each patched file keeps a .orig copy):
1. nemotron_h.py: quantized lm_head (quant_config + params_dtype for Marlin), and an optional lm_head that holds only
   rows from config.lm_head_row_offset on (the picture tokens); compute_logits pads the rest with -inf.
2. relu^2 as one Triton kernel, in the MoE activation and in ReLUSquaredActivation (shared experts).
"""
import os, shutil, sys
V = sys.argv[1]
def patch(rel, pairs):
    p = os.path.join(V, rel)
    if not os.path.exists(p + ".orig"):
        shutil.copy2(p, p + ".orig")
    s = open(p + ".orig").read()
    for old, new in pairs:
        assert s.count(old) == 1, (rel, old[:60])
        s = s.replace(old, new)
    open(p, "w").write(s)
    print("patched", rel)

patch("model_executor/models/nemotron_h.py", [
("""        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "lm_head"),
        )

        self.logits_processor = LogitsProcessor(config.vocab_size)""",
"""        # local patch: the lm_head may be quantized, and may hold only rows from lm_head_row_offset on
        self.lm_head_row_offset = int(getattr(config, "lm_head_row_offset", 0) or 0)
        self.lm_head = ParallelLMHead(
            config.vocab_size - self.lm_head_row_offset,
            config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.lm_head.params_dtype = vllm_config.model_config.dtype  # Marlin's fp4 repack reads it

        self.logits_processor = LogitsProcessor(config.vocab_size - self.lm_head_row_offset)"""),
("""        logits = self.logits_processor(self.lm_head, hidden_states)
        return logits""",
"""        logits = self.logits_processor(self.lm_head, hidden_states)
        if self.lm_head_row_offset and logits is not None:   # local patch: rows below the offset can't be sampled
            full = logits.new_full((logits.shape[0], self.lm_head_row_offset + logits.shape[1]), float("-inf"))
            full[:, self.lm_head_row_offset:] = logits
            logits = full
        return logits"""),
])
patch("model_executor/layers/fused_moe/activation.py", [
("""    elif activation == MoEActivation.RELU2_NO_MUL:
        F.relu(input, inplace=True)
        torch.square(input, out=output)""",
"""    elif activation == MoEActivation.RELU2_NO_MUL:
        from vllm.model_executor.layers.relu2_triton import relu2  # local patch: one kernel, not two
        relu2(input, out=output)"""),
])
patch("model_executor/layers/activation.py", [
("""    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        # TODO : implement cuda kernels
        return self.forward_native(x)


# --8<-- [start:xielu]""",
"""    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.model_executor.layers.relu2_triton import relu2  # local patch: one Triton kernel
        return relu2(x)


# --8<-- [start:xielu]"""),
])
shutil.copy2(os.path.join(os.path.dirname(os.path.abspath(__file__)), "relu2_triton.py"), os.path.join(V, "model_executor/layers/relu2_triton.py"))
print("added model_executor/layers/relu2_triton.py")
