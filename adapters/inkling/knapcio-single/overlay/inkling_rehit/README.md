# inkling_rehit

`INKLING_REHIT=1` selects a real convolution-state checkpoint at prompt length
minus 128 for a page-aligned prompt. Unset or `0` installs nothing. This is an
import-time overlay for the pinned SGLang image, not an engine-file patch.

An identical completion must still forward at least its final input token to
produce logits. SGLang bounds its prefix match to `input_len - 1`. A hybrid
checkpoint exactly at a page-aligned prompt end cannot satisfy that bound;
the preceding prefill chunk's checkpoint can be thousands of tokens earlier.

The hook wraps `ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend`.
Only on the terminal prefill, it temporarily supplies `prompt_len - 128` to
the existing branch-checkpoint selector and restores the original branch field
in `finally`. SGLang's own `TrackingAdvance` records that depth. Its existing
Inkling convolution gather copies the actual last three conv input rows ending
at that depth into the normal tracking slot, independently at every conv stream
and loop visit. The working state advances through the complete prompt as before.
The cache publishes the selected state, its actual token key and the SWA window
behind it. No fabricated state, logits cache or response cache is involved.

Cold forwards keep their original chunk lengths, model operations and working
states. They use the existing checkpoint slot and the same gather kernel, merely
with different input indices. The hook allocates no GPU tensor and adds no kernel.
Changed replay shapes can affect the engine's existing allocator watermarks;
the qualification report includes those measured differences.
This is B bookkeeping for cold prefill; the shorter replay extend changes the
floating-point execution schedule (the recipe's F class). Greedy identity must
be measured separately for cold/unchanged cases and changed replays.

Scope is deliberately narrow: Inkling2 loop, DFLASH, TP1, no DCP, device-only
`UnifiedRadixCache` with state and SWA prefix sharing, extra tracking buffer,
128-token page and checkpoint grid. PP and disaggregated serving are excluded.
Prompt length must exceed 4096 and the effective prefix-tail max-input cutoff, end exactly
on the grid, and the final extend must contain at least two pages. Existing
branch checkpoints take priority. Sessions, multimodal, input embeddings,
positional overrides, disabled cache insertion, dLLM and logprob requests
keep the stock selector. Non-aligned prompts already select their last complete
page and are unchanged. The prefix bound, prefix tail, snapshots, prompt touch
and packed KV hooks are untouched.

Tradeoff: this replaces the terminal tracked checkpoint, rather than adding
another state slot. A subsequent appended prompt may need to recompute one more
128-token page. Long generated outputs can naturally plant a newer checkpoint;
normal LRU/state-path-cap eviction still applies. No promise of a retained hit
under arbitrary cache pressure is made. Qualification and memory receipts live
in `results/v299-gate/` and `docs/benchmarks.md`.

Integration is included in `overlay/sitecustomize.py` and `scripts/launch.sh`.
The launcher enables `INKLING_REHIT` only for the SGLang DFlash2 overlay profile;
**the release default is off**; `REHIT=1` opts in and `REHIT=0` disables it.
The two-box sequential replay matrix found a repeated aligned-append latency penalty; see [benchmarks](../../docs/benchmarks.md#v299-release-gate-and-exact-replay). `SPEC=dspark` and `OVERLAY=0` keep it inactive.
The per-request guards preserve the stock selector for multimodal requests.
Release qualification and the final default decision are in `docs/benchmarks.md`.

Source hashes and the wrapped signature fail closed with `RehitFatal`, a
`BaseException` subclass. Install before `schedule_batch` imports. The package
imports neither torch nor SGLang at installation. CPU tests:
`python3 -m unittest discover -s overlay/tests/rehit -v` from the recipe root.
The scheduler tests are portable; the launcher tests require Linux and a full recipe mount in the pinned image. Test fixtures
contain Apache-2.0 SGLang excerpts and their licence. Qualification applies to
the v2.9.8 prefill overlays; changes to their state-gather call sites need a new audit.

Idea credit: Jason McCartney (Enntity), SparkInkling / Atlas engine,
SparkInkling `995d43edf0b3e3ca938bbac8bbde8f0db261a043`, Atlas
`d69f6adfb7d1feb48a91fd18d1d7a4cab3ca9993`, AGPL-3.0-only: exposing the exact
replay gap, idea only, no code copied. Reproduction follows the RigMark
`946394fa` / SparkModelBench `293a44f` raw-token cold/replay protocol. The
implementation independently uses SGLang's existing checkpoint machinery.

## Release qualification limits

**Rehit is opt-in (`REHIT=1`); the default is `REHIT=0`. Concurrency and eviction qualification is still missing.**
The sequential matrix does not qualify eligible concurrent replays, shared/distinct salts under concurrency,
eviction pressure, flush/reuse or SWA-boundary lifecycle behavior. The default-off agent/stress runs do not activate
those paths. Changed schedules can change greedy output; first-divergence token/logit diagnostics were not captured,
so the differences are not established near-ties. Keep the feature opt-in pending that work (Astra B2).

The first sequential matrices and clean Spark_05 default-off gate are in [release receipts](../../results/v299-gate/). The Spark_06 gate was superseded after foreign-container overlap and is excluded.
