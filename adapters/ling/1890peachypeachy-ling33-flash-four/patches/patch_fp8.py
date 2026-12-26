"""Write a copy of dev872 fp8.py whose routed experts can be ModelOpt W4A16 NVFP4. Usage: patch_fp8.py IN OUT"""
import sys
s = open(sys.argv[1]).read()
a = '            if self.store_dtype == "mxfp4":\n'
assert s.count(a) == 1
s = s.replace(a, '''            if self.store_dtype == "nvfp4a16":
                # Ling 3.3 hybrid: block-FP8 trunk with ModelOpt NVFP4 experts.
                from vllm.model_executor.layers.quantization.modelopt import (
                    ModelOptNvFp4Config,
                    ModelOptNvFp4FusedMoE,
                )

                return ModelOptNvFp4FusedMoE(
                    quant_config=ModelOptNvFp4Config("W4A16_NVFP4", True, None, [], 16),
                    moe_config=layer.moe_config,
                )
''' + a)
compile(s, "fp8.py", "exec"); open(sys.argv[2], "w").write(s)
