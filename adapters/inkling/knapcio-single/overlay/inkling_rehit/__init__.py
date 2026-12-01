"""Select a real pre-terminal convolution checkpoint; no model/chunk/kernel changes."""
import functools
import inspect
import os
import sys

from . import _hook

MODULE = "sglang.srt.managers.schedule_batch"
METHOD = "_mamba_radix_cache_v2_req_prepare_for_extend"
MARK = "_inkling_rehit"
STATE = {"installed": False, "selected": 0, "min_prompt": 4096}


class RehitFatal(BaseException):
    """A compatibility failure must escape SGLang's model-import handlers."""


def boundary(batch, req, mod):
    """A checkpoint the existing Inkling conv gather can compute from this extend."""
    tree = batch.tree_cache
    if (type(tree).__name__ != "UnifiedRadixCache" or tree.disable
            or not tree.is_mamba_enabled or not tree.is_swa_enabled
            or not tree.enable_mamba_extra_buffer or not tree.supports_prefix_sharing()
            or getattr(tree, "cache_controller", None) is not None
            or getattr(tree, "linker", None) is not None):
        return None
    parallel = mod.get_parallel()
    if parallel.dcp_enabled or parallel.tp_size != 1 or parallel.pp_size != 1:
        return None
    if mod.get_disagg().disaggregation_mode != "null":
        return None
    if getattr(batch.model_config.hf_config, "model_type", None) != "inkling2_loop":
        return None
    algorithm = mod.get_spec().speculative_algorithm
    name = getattr(algorithm, "name", algorithm)
    if not isinstance(name, str) or name.strip().upper() != "DFLASH":
        return None
    if (req.session is not None or req.session_id is not None or req.return_logprob
            or req.is_dllm() or req.multimodal_inputs is not None
            or req.input_embeds is not None or req.positional_embed_overrides is not None
            or req.skip_radix_cache_insert
            or req.mamba_branching_seqlen is not None):
        return None
    prompt = len(req.origin_input_ids)
    grid = mod.mamba_checkpoint_grid(tree.page_size)
    # Keep the short-prompt prefix-tail policy exactly as released. Restrict the
    # first version to the qualified page/grid and single-rank serving recipe.
    if grid != 128 or mod.mamba_cache_chunk_size() != 128 or tree.page_size != 128:
        return None
    if (prompt <= STATE["min_prompt"] or req.extend_end != prompt
            or len(req.full_untruncated_fill_ids) != prompt
            or prompt % grid or req.prefix_len % grid
            or req.extend_len < 2 * grid):
        return None
    return prompt - grid


def make_prepare(orig, mod):
    @functools.wraps(orig)
    def prepare(self, req):
        end = boundary(self, req, mod)
        if end is None:
            return orig(self, req)
        previous = req.mamba_branching_seqlen
        # The stock branch path selects end+1 as its track selector, gathers
        # exactly the real conv inputs ending at end, and publishes end through
        # TrackingAdvance. The working state still advances through the prompt.
        req.mamba_branching_seqlen = end
        try:
            result = orig(self, req)
        finally:
            req.mamba_branching_seqlen = previous
        STATE["selected"] += 1
        if STATE["selected"] == 1:
            print(f"[inkling_rehit] first selection: prompt={req.extend_end} "
                  f"prefix={req.prefix_len} checkpoint={end} selector={result.track_seqlen}",
                  file=sys.stderr, flush=True)
        return result

    setattr(prepare, MARK, True)
    return prepare


def patch(mod):
    cls = getattr(mod, "ScheduleBatch", None)
    orig = getattr(cls, METHOD, None)
    try:
        params = inspect.signature(orig).parameters if orig is not None else {}
    except (TypeError, ValueError) as exc:
        raise RehitFatal(f"inkling_rehit: uninspectable {METHOD}") from exc
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if list(params) != ["self", "req"] or any(p.kind not in positional for p in params.values()):
        raise RehitFatal(f"inkling_rehit: unexpected {METHOD} signature")
    if getattr(orig, MARK, False):
        return
    setattr(cls, METHOD, make_prepare(orig, mod))
    print("[inkling_rehit] patched ScheduleBatch checkpoint selector", file=sys.stderr, flush=True)


def install(env=None, root=None):
    env = os.environ if env is None else env
    value = env.get("INKLING_REHIT", "0").strip()
    if value not in ("", "0", "1"):
        raise RehitFatal("inkling_rehit: INKLING_REHIT must be 0 or 1")
    if value != "1" or STATE["installed"]:
        return False
    if MODULE in sys.modules:
        raise RehitFatal("inkling_rehit: install before schedule_batch is imported")
    from . import _sources
    _sources.check(root)
    try:
        raw = env.get("INKLING_DFLASH_PREFIX_TAIL_MAX_INPUT", "").strip()
        STATE["min_prompt"] = max(4096, int(raw or "4096"))
    except ValueError as exc:
        raise RehitFatal("inkling_rehit: invalid prefix-tail max input") from exc
    _hook.when_imported(MODULE, patch)
    STATE["installed"] = True
    print("[inkling_rehit] armed: real prompt-end-minus-128 conv checkpoint; "
          "Inkling2 loop / DFLASH / device hybrid cache / page 128 / TP1", file=sys.stderr, flush=True)
    return True
