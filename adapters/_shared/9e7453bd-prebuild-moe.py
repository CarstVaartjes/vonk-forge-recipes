"""Prebuild FlashInfer's patched CUTLASS fused-MoE module for sm_121a and place it where the runtime loads it.

The build call is the one in sojufx's docker/Dockerfile. FlashInfer loads a module from
``<flashinfer>/data/aot/<name>/<name>.so`` before it looks in any JIT cache, so the module built here into
root's cache (the kit serves as root) is copied there: the non-root runtime on a read-only root loads it as is.
The copied path is written to /opt/vonk/build/moe-module-path for the build-time sm_121 scan.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from flashinfer.jit import env as jit_env
from flashinfer.jit.fused_moe import gen_cutlass_fused_moe_sm120_module

spec = gen_cutlass_fused_moe_sm120_module()
spec.build(verbose=False)
built = spec.jit_library_path
if not built.is_file():
    raise SystemExit(f"the fused-MoE build left no module at {built}")
placed = jit_env.FLASHINFER_AOT_DIR / spec.name / jit_env.jit_library_name(spec.name)
placed.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
shutil.copyfile(built, placed)
placed.chmod(0o644)
if not spec.is_aot or spec.get_library_path() != placed:
    raise SystemExit(f"FlashInfer does not load {placed} as the prebuilt {spec.name}")
Path("/opt/vonk/build/moe-module-path").write_text(str(placed), encoding="utf-8")
print("NEMOCHONK_MOE_PREBUILT", spec.name, placed)
