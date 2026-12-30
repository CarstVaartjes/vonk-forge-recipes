# Create and update recipes

Use this workflow for a new recipe, an upstream refresh, or a targeted fix.
The outcome is a runnable recipe with exact inputs, useful version information,
and a self-contained downloadable package. A repository recipe is expected to
work; authors do not maintain a separate approval or readiness lifecycle.
The repository process and supported-contract policy live in AGENTS.md.

## Hardware qualification status

Qualification is derived from hardware evidence, never an authored recipe label.
A proven recipe stays proven until a hardware test on the same identity says
otherwise. Updating a recipe, runtime image or Model creates a re-check, never
an advance declaration that the recipe is broken. Evidence is newest-only (AGENTS.md
§Sweep evidence workflow): a revert to a digest whose records were dropped is
treated like new content and re-tested (Re-check after a pass, Fix to verify
after a recipe failure), never restored from old evidence. Quality notes do not
turn a successful hardware check into a failure. A missing historical Spark
count does not change a matching recipe digest, which already binds topology;
local proof survives while public certification still requires recorded platform
provenance. An unrecorded historical image is unknown, not a changed image pin:
matching recipe, resolved Models and recorded topology retain local proof unless
image-bound evidence establishes a different runtime. Restoring that proof must
retain its measured identity, never fill missing pins from the current library.

`RecipeQualificationEvidence` and `derive_status` (`recipe_tooling.qualification.status`) are the authority. Evidence lives
separately in `qualification/evidence/<publisher>/<recipe-slug>.json`; recording
it never changes the recipe's content digest. Each record binds recipe
`content_sha256`, resolved runtime image digest/build key, Model digests, test
date, Controller source/version, agent version, GB10 hardware class and Spark
count/topology. Unknown historical provenance stays unknown. Public evidence
has closed summaries/codes and digest references, never raw messages, host
names, addresses, run/request/operation ids, paths or credentials.

The local sweep view uses the `QualificationStatus` values. Their user-facing
meanings, and which status counts as verified, have one owner:
`contracts/src/vonk_forge_contracts/vocabulary.py`; do not restate them here.
The view adds detail per status: for Re-check, the recipe, image and/or Model
changes (an image-less pass superseded by image-bound evidence names the image)
and the last successful test; for Failed: recipe, the cause and public
fix reference, or “needs fix”; for Blocked: platform, never recipe blame; for
Testing now, the prior proof stays visible.

The signed catalog's per-recipe `qualification` is recomputed at publication
against the recipe, image and Models in that release. It publishes Working,
Re-check, Fix to verify, Failed: recipe, or **Not yet verified**, with a reason
(never tested, needs more Sparks, platform issue under fix, or incomplete
historical provenance). A recipe that passed before and then changed identity, or hit a platform fault on its current identity, publishes Re-check until re-tested, never Not yet verified. Fleet/lane states remain local. Working requires exact
resolved identity and recorded platform provenance. The proof includes the
Controller release, so consumers can show whether it was proven on the user's
same, older or newer platform; it is not a claim about an untested platform.
Normal library refresh delivers the newest evidence. Controllers must retain
published proof and use the shared contract rather than storing a status label.

## 1. Establish the change

Follow [`AGENTS.md`](../AGENTS.md) for branch isolation and repository checks.
Inspect the closest existing recipe and Model before choosing a contract shape.

State which kind of work you are doing:

- **Create:** add a supported model/variant or a distinct way to run it.
- **Refresh:** compare existing immutable inputs with current upstream sources
  and adopt applicable changes.
- **Repair:** correct a specific execution, packaging, or metadata problem.

Do not report a structural edit or repair as a complete upstream refresh. For
a catalog-wide request, account for every recipe, including unchanged recipes.

## 2. Check the actual upstreams

Inventory the sources used by the recipe: primary and companion models,
engine or specialized fork, wrapper/adapter code, build dependencies, patches,
and every external Dockerfile base image. A multi-stage Dockerfile can have
several independent base images. For creator intake, inspect new runtime/model
profiles inside older tracked repositories as well as newly created ones;
The new-repository scan follows the GitHub accounts that `display/creators/*.json` `owners` claim. A README inventory does not establish
coverage of every branch or runtime file. This is an author review obligation,
not an automated completeness guarantee.

Use primary sources: release notes, model cards, repository commits and diffs,
Dockerfiles, image manifests, and upstream tests. Resolve tags and branches to
immutable revisions or image digests. Record the time of the check and the
exact source URLs. An inaccessible source is unverified, not unchanged.
Confirm that every artifact the creator's build fetches (wheels, CUDA builds,
images) is still published at its pin; a build that is no longer published is a
missing input to vendor or replace with evidence, never an assumption. When the
creator's image is gone, the replacement is the creator's exact engine commit
built with the creator's build configuration: the same CUDA toolkit version and
GPU arch list (and the same torch and FlashInfer when installing a published
wheel). Its evidence is the hardware try, preceded by a build-time scan that the
kernel libraries the recipe uses carry code sm_121 can load (cubins sm_121,
sm_121a or sm_121f, or plain or family sm_120 or sm_120f; PTX only when it is
not arch-specific and targets 121 or lower, or sm_121a); sm_120a-only code does
not load, and every file with device code needs at least one loadable image
(`adapters/_shared/scan-sm121.py`, shared into the context; every image that compiles against CUDA runs it, `check-source-build`).
Where the binary itself shows no device code, as with TensorFold, scan its `.fatbin` files with `--require`. Another build of the same commit (a different toolkit or arch list)
ships different GPU kernels: it is a new runtime that needs its own hardware proof.

Compare each previous pin with the proposed pin in the same source repository.
Inspect relevant changed files as well as commit subjects. Distinguish actual
weights, tokenizer, configuration, runtime, and build changes from documentation
or metadata changes. Check renamed/removed options and whether the selected
ARM64 image, CUDA stack, patches, and Spark topology still fit together.

Follow the recipe's intended upstream. A specialized fork may contain required
support absent from the newest generic engine. Keep such a pin with a concrete
reason, or port its required behavior before replacing it. Do not use mutable
`latest` references in the resulting execution contract.

`tools/recipes-cli check-upstream-drift` can help inventory watched sources, but verify its
coverage before relying on it. A clean report for watched sources does not
prove that every embedded source, container, or dependency is current.

The drift audit (`.github/workflows/upstream-drift.yml`) also files one issue per
creator finding for the recipe agent, never changing a recipe itself:
`upstream-superseded` (a pinned repository's README names its successor),
`upstream-new-repo` (a followed creator's repository created in the last 30 days names a carried family in the repository name, or in the description with a version or size closely after it),
`upstream-renamed` (GitHub or Hugging Face answers a Model's repository under a new name; the Controller refuses GitHub's redirect, so point the Model source at the new name; it follows Hugging Face's, so there a proven recipe takes the new name, which changes the Model's digest, with its next change; recipe and kit references are never fetched, so a rename there files nothing),
`upstream-pin-gone` (the Hugging Face revision or GitHub release a Model pins no longer exists although its repository does, so a recipe that uses it no longer installs; a repository that answers 401 or 404 as a whole is a `missing` observation)
and `upstream-kit-moved`. The drift tool never closes these issues: a recipe PR that resolves one writes `Closes #N` for it in its description. The refresh judges only the files a recipe uses, so a kit
move that adds another tier or changes a launch script we only mirror is a noop there.
`upstream-kit-moved` covers that gap (`upstream_drift/kit_moves.py`): a kit in a
`kit-lock.json` is compared by content, file blob by file blob, with its default branch
head, never a release (a stale release would hide the head for good). GitHub trees are
read per top-level directory, skipping one that is unchanged or never runs, so a
rewritten history, a mode-only change, a move of more than 300 files or a huge
experiments tree needs no special case; a changed directory GitHub cannot list whole
is listed itself, keyed on its tree. It lists every deployment file (scripts, service
units, compose and image files, patches, YAML/TOML/env configs, launch-named Python)
whose blob differs from any of the kit's pins, except a shell script or Makefile none of
the kit's adapters names (`catalog_view.unnamed_build_files`) with no launch
word (launch, serve, run, start, ...) at a name-token boundary anywhere in its path and
not beside a file an adapter uses: a creator's test, bisect or upstreaming script is no
tier, while any launch-named script, named by an adapter or not, is judged.
An adapter without `kit-lock.json` whose `vendored-upstream.json` `source` repository an adapter's kit-lock names is carried at that `source` commit.
And it lists every runtime file an adapter vendors
or declares (marked "an adapter uses it", listed first) that differs from the pin of that
adapter or went away. A pin's scope is the directories of the files its adapters use, copied
text files aside (the root when one is a top-level file, and for a pin whose adapter builds from the whole
kit: `kit.whole` in its manifest, the default, and not scoped to a cited subdirectory, the
refresh's `judges_whole_kit`): content a pin carries inside its scope was
judged by that recipe's author and is not listed. So a tier added between two pins is
not lost behind the newer one unless it sits in the newer pin's scope: when one recipe
follows a kit at its head through a top-level file and another stays at an older pin,
the files the newer pin added are not listed again, while in a kit of many models another model's
new tier is, and so is any change after every pin and a change to a file the older
pin's adapter uses. What never runs is one rule shared with the refresh
(`refresh_upstream/model.py` `never_runs`): top-level docs, tests, bench, CI, picture, website (`site`) and editor or coding-agent (`.agents`, `.claude`, `.cursor` and the like)
directories; tests, results, logs, raw, experiments, qualification, monitoring, receipts,
systemd and windows directories at any depth; other hardware's directories (`rtx-*`
except `rtx-spark`, a GB10; `geforce-*`, `dgx-station*`, `station*`, `mac-*`, `strix-*`, `cpu-*`,
`v100`); `port*.sh` porting scripts, `performance.yaml` records and `vectors.json` test files (a Kindling model's regression vectors). A pin GitHub no longer has carries no
file: what its adapters use counts as added. The issue lists those files and the README
lines the head added; decide per file: a new tier is a new recipe (a different engine is a separate
recipe), a changed default of a tier we carry is a refresh, nothing relevant closes it.
Its key is the kit plus a digest of the flagged files' blobs: a closed issue stays
closed while later moves touch only docs or results, a changed or new deployment file
files again, and an open issue of the same kit is retitled and refreshed instead of
duplicated. The record keeps one digest per flagged file, head blob and pin blob it
differs from (`judged`). A finding whose every file the
closed issues of the kit together already judged (a narrower rule, a pin that caught
up) files nothing; a creator revert to a judged blob past a newer pin files again. Vendored copies count under their upstream names (`renamed`,
`renamed_dirs`, `upstream-`/`.upstream`, as `check-vendored-upstream` maps them).

GitHub drops scheduled runs, so the daily cron of the drift audit and the hourly one of
the refresh are fallbacks: an external scheduler dispatches both workflows
(`workflow_dispatch`), and a dispatch always runs the full check.

## 3. Author the Model and Recipe

The [Pydantic definitions](../contracts/src/vonk_forge_contracts) are the source
of truth; the [generated JSON Schemas](../contracts/src/vonk_forge_contracts/schema)
(`recipe-definition-v5`, `model-definition-v5`, `recipe-display-v5`,
`model-display-v5`, `recipe-api-v5`) state every field's shape, bound, enum and default. Use the
[examples](../contracts/src/vonk_forge_contracts/examples) (a Recipe, Model and
display for each shape) for structure only; replace synthetic identities and
data with verified inputs.

The roots are strict: authoring rejects unknown fields. Do not use lenient
published-document readers to bypass producer validation (`tests/tools/test_contracts.py`).

| Document | Required structure (read the definitions for typed variants); every document also writes its defaulted `kind` (`model`, `recipe`, `recipe-display`, `model-display`, `recipe-api`) |
| --- | --- |
| Model | `identity`, `dependencies`, `source`, `format`, `files`. |
| Recipe | `identity`, `models`, `execution`, `runtime`, `topology`, `interfaces`, `validation`, `provenance`, `settings`, `release`; `options` is optional. |
| Recipe display | `identity` (the Recipe's), `title`, `description`, `tags`; `alignment`, `knobs`, `component_bindings` and `origin` are optional. |
| Model display | `identity` (the Model's own `publisher`/`slug`), `family_title`, `model_title`, `description`, `tags`, and the Model's declared facts: `modalities`, `capabilities`, `license`; `lineage` (its place in the catalog hierarchy) is required for a Model a recipe serves first and absent for a helper. |
| Family display | `slug`, `title`, `lines` (each `slug`, `title`, `models` oldest first, optional `about`), `about`. |
| Engine display | `slug` (the `runtime.engine` word), `title`, `homepage`, `about`; `spdx` when the word is one project. |
| Creator display | `slug`, `title`, `homepage`, `owners` (the source accounts it claims), `about`. |
| Recipe API | `identity` (the Recipe's), `api` (a `chat`, `decision`, `audio_transcription`, `audio_speech`, `embedding`, `detection` or `realtime` block, every field required), `option_choices`. |

A document holds execution data only. What a person or a filter reads about it
(titles, description, tags, and a Model's `modalities`, `capabilities` and
`license`) lives in its display file, `display/recipes/<slug>.json`
or `display/models/<slug>.json`, one per document and no orphan (`RecipeDisplay`,
`ModelDisplay`, checked by `recipe_tooling.library_checks.validate_library`). A display edit never changes a
document, its `content_sha256`, its evidence or its proven status; a change that
alters what runs edits the document. Read display through `src/recipe_tooling/qualification/documents.py`
(`recipe_display`, `model_display`), never off a document.
A recipe display's `component_bindings` lists the `models[].id` bindings that are
components of the launch rather than what it serves: a drafter or speculative
head, an engram source, an encoder or VAE taken from another Model, a weight
part. Absent, every binding is an endpoint. List every binding whose Model is a
component in this recipe, whatever its display capabilities are today;
co-served Models (a TTS voice-design and base pair), a vision tower the launch loads to take images, and a base the recipe's
LoRA or distilled weights run on stay endpoints. `library_checks.validate_library` refuses an id
the recipe does not bind and a display that lists every binding. The served
capabilities, the qualification vision check (`multimodal`) and `tools/recipes-cli check-recipe-api`
read endpoint Models only, through `RecipeDisplay.is_endpoint`.
Display text and tags never state verification status; the status badge owns it.
A description does not say a recipe is a "Candidate", pending, untested or awaiting
physical acceptance or qualification, and no recipe carries the `candidate` or
`physical-acceptance-required` tag.

### Recipe API facts

Each catalog entry carries `served_capabilities`, the capabilities its launch
serves (names from the capability vocabulary), derived by
`recipe_tooling.qualification.api_checks.served_capabilities` and never authored: the endpoint Models' display
capabilities (`endpoint_capabilities`; a `component_bindings` entry's Model never
counts), with the input understanding ones taken from what the API accepts (any option
choice counts), and `tool-use` / `reasoning` dropped when every chat block says
`none`. A recipe without an API document keeps its Models' capabilities. The
site, Controller and vonkctl read this key rather than re-deriving it.

An OpenAI-interface generation, decision, embedding or detection recipe also has `api/recipes/<slug>.json`
(`RecipeApi`, `kind: "recipe-api"`): what a client may rely on when it calls the
route. It is a sibling like the display: editing it never changes the recipe's
`content_sha256`, its evidence or its proven status, and a recipe without one
publishes no gateway facts (the block is optional at contract level; the guard
requires it on every serving recipe in the library). The `api` block is discriminated
by `mode`, and every field is written down, "not applicable" included (`false`,
`{"kind": "none"}`, `null`):

- `chat`: `max_output_tokens` (`{"value": N}` or `{"setting": "context_tokens"}`),
  `default_output_tokens` (`{"argument": "<runtime argument>"}`, read from the
  recipe's arguments so the number is never copied; `{"value": N}` only when the
  server code fixes it, as TensorFold does without `--max-tokens`; or
  `{"remaining": "context"|"slot_context"}`),
  `max_input_tokens` (`null`, or the engine's own lower prompt cap: TRT-LLM
  without chunked prefill, a llama.cpp slot's share of `--ctx-size`),
  `input_modalities` (`text`, `image`, `video`, `audio`, `pdf`), `audio_output`,
  `reasoning`, `tools`, `structured_output`, `system_messages`, `streaming`,
  `endpoints`.
- `reasoning` is `{"kind": "none"}`, `{"kind": "always-on", "effort": ...}` or
  `{"kind": "switch", "via", "keys", "on", "off", "default": "on"|"off"|"model",
  "effort": ...}`. `always-on` means no request turns reasoning off, also when
  the checkpoint decides per turn and a thinking flag only lowers the effort, so
  its levels never hold `none`, even when the template accepts that word.
  `effort` is `null`, `{"kind": "levels", via, key, levels, default}` with the
  default one of the levels, or `{"kind": "text", via, key, default}` when the
  template takes any string (`default` `null`: with none set, the template writes
  no effort). List exactly the names a client picks that the template or engine
  accepts; where the build context holds a chat template with a closed set of
  efforts, each level must be in it (TensorFold translates names itself and is
  not judged). An engine's numeric scale
  behind them, or a boolean prompt flag, is not an effort. A `text` effort needs
  a platform that executes it (`effort_kinds` in its `platform-features.json`,
  checked by `tools/recipes-cli check-platform-contracts`). State what
  this route's engine and template do, not what the model family does.
- `tools` is `{"kind": "none"}` or `{"kind": "supported", "tool_choice": [...],
  "parallel_calls": bool}`; an empty `tool_choice` means the field is only a
  prompt nudge, and `none` is implied and never listed. llama.cpp compiles
  `required` into a grammar when it recognises the template's tool-call format (a
  parser in `common/parsers/` or its automatic one); list `named` only when the
  pinned server reads a `tool_choice` object (an older one logs a warning and
  falls back to `auto`) and the parser the template routes to restricts its tools
  to the named one (it loops with `common_chat_foreach_tool`; one that loops over
  every tool only forces some call).
- An input a recipe tag names (`vision`, `image-input`, `video`, ...) is accepted by
  the default launch or by an option choice.
- `decision` (the `/v1/systemone` recipes): `max_input_tokens` and
  `input_modalities`, plus the born-optional `decision_attention_layouts`: the
  `read_kwargs.decision_attention_layout` values the launch serves besides the
  default `state_sees_own_question` (never listed), such as
  `state_sees_no_questions`, the packed read of vLLM's NemotronForDecision. List
  one only when the engine reads it (an engine without `read_kwargs`, such as
  the D3 recipes' vLLM, ignores it), and add a serving check that sends it
  (`check-recipe-api` refuses a listed layout no check sends). The gateway
  answers any unlisted layout with HTTP 400. A synthetic example is
  `recipe-api-decision.json`.
- `audio_transcription` and `audio_speech` are LiteLLM's own `model_info.mode`
  names, one block and one endpoint per mode, so an audio block has no
  `endpoints` and no token or modality fields: the consumer derives
  `/v1/audio/transcriptions` or `/v1/audio/speech` from the mode. Field names are
  OpenAI request parameter names. A route that also answers chat is still one
  mode: declare the one the recipe is loaded for.
  - `audio_transcription` (on vLLM only a model class with
    `supports_transcription`, so check the engine first): `input_formats` (of
    flac, m4a, mp3, mp4, mpeg, mpga, ogg, wav, webm), `max_file_bytes` (the
    engine's upload limit, at most `MAX_AUDIO_FILE_BYTES` = 256 MiB, the bound the
    gateway's edge admits; an engine set higher states 256 MiB), `max_audio_seconds` (the engine's decode limit, or
    `null`), `languages` (two-letter ISO 639-1 values of `language`),
    `response_formats` (of json, text, srt, verbose_json, vtt, diarized_json),
    `prompt` and `temperature` (the engine honours that OpenAI parameter) and
    `timestamp_granularities` (of word, segment; `[]` offers none). Example:
    `recipe-api-transcription.json`.
  - `audio_speech`: `voices` (the values of `voice`; the first is the route's
    health-check voice), `response_formats` (of mp3, opus, aac, flac, wav, pcm),
    `instructions` and `speed` (the engine honours that OpenAI parameter) and
    `max_input_chars` (the bound of `input`). Example: `recipe-api-speech.json`.
- `embedding` is LiteLLM's `model_info.mode` for `POST /v1/embeddings`, served by a
  recipe of `settings.kind: embedding` (which has no `context_tokens`). The block has
  no `endpoints`: `max_input_tokens` (the engine's sequence limit, required),
  `input_modalities` (text required; what the route takes **through the gateway**, so
  `image` stays `false` until an image path through it exists), `output_dimensions`
  (the native vector size), `matryoshka_min_dimensions` (`null` when the request's
  `dimensions` is not honoured, else the smallest size the engine truncates to, at
  most `output_dimensions`) and `encoding_formats` (of float, base64; unique).
  Example: `recipe-api-embedding.json`. The mode is an executed word: the Controller's
  `platform-features.json` must list it before a recipe uses it. The Model needs
  the `embeddings` modality and the `embedding` capability (`check_api_models`).
  Its smoke cases must include one that calls `/embeddings` (see below).
- `detection` (ours; LiteLLM has no such mode) is `POST /v1/detect`, one image in and
  labelled boxes out, served by a recipe of `settings.kind: detection` (no
  `context_tokens`, no token batch; `concurrency` only when the engine takes it as
  a launch argument, never a benchmark's stream count). The block has no
  `endpoints`: `task` (the engine's own word: `detect` for a fixed class list,
  `pose` for boxes with body keypoints, `open_vocab` for the classes a request
  names in free text), `image_size` (the square letterbox side the engine uses when
  a request names none, the creator's `image_size`), `max_image_size` (the largest
  `imgsz` a request may name; tessera's is 2048), both multiples of 32, and
  `classes` (the labels the route finds; for `open_vocab` the ones it finds when a
  request names none, the creator's `classes`). The request and response are typed
  in `detection.py` (`DetectionRequest`, `DetectionResponse`, from tessera v0.7.7):
  JSON with the image as a `data:` URI, because the gateway routes a request by its
  `model` field and carries the JSON form only (the engine's multipart and raw
  image forms do not pass it). Example: `recipe-api-detection.json`. The mode is an
  executed word, as `embedding` is. The Model needs the `image` modality and the
  capability its task finds: `object-detection` (`detect`, `open_vocab`) or
  `pose-estimation` (`pose`) (`check_api_models`, `DETECTION_TASK_CAPABILITIES`).
  The image is the task's input, not understanding: a detection route adds no
  `image-understanding` to `served_capabilities`. Its smoke cases must include one
  that calls `/detect`: `DET_PERSON` (`detect`), `DET_POSE` (`pose`, 17 keypoints)
  or `DET_PROMPT` (`open_vocab`, `classes: ["person"]`), all on the CC0 frame
  `detect-person-jpg`.
- `realtime` is LiteLLM's own `model_info.mode` word: the OpenAI Realtime WebSocket
  at `GET /v1/realtime`, served by a recipe of `settings.kind: generation`. The block
  has no `endpoints`; `max_context_tokens` is `{"setting": "context_tokens"}` and the
  launch binds the engine's context argument to that setting (both are checked, as
  for chat, so the number cannot drift from the launch). The session count
  is the `concurrency` setting, never a field of the block. `conversation` says
  whether `intent=conversation` is served (false: transcription only, which has no
  audio output and no tools). `input_formats` and `output_formats` are OpenAI's
  names (`pcm16` is PCM16LE mono at 24 kHz; `g711_ulaw` and `g711_alaw` run at
  8 kHz); `voices` (the `voice` values, the first the default) and `output_formats`
  are listed exactly when `audio_output` is true. `turn_detection` lists the
  server-side kinds the route offers (`server_vad`, `semantic_vad`); a manual
  `input_audio_buffer.commit` is always served and never replies by itself, so a
  client sends `response.create` after the transcript. `tools` is stated as for
  chat; `interruptions` is barge-in with `conversation.item.truncate`.
  `echo_cancellation` is a published fact for clients (false: use a headset or an
  echo-cancelling client) and never gates the recipe. Thinking and sampling are
  per-request, not fields. The Model set needs `speech-recognition`, plus
  `text-to-speech` when `audio_output`, `chat` when `conversation` and `tool-use`
  when `tools` is supported (`check_api_models`); the route accepts audio, plus text when `conversation`, and
  `served_capabilities` keeps `tool-use` only when `tools` is supported and always
  drops `reasoning` (the replies are rendered with thinking off). The mode is an
  executed word, as `embedding` is. The shared exchange both repositories read is
  `api-vectors/realtime-exchange.json` (one manual-commit session in OpenAI's GA
  event names); the repository keeps no model of the protocol. Example:
  `recipe-api-realtime.json`. A realtime recipe lists `RT_VOICE_JFK`, the one
  `transport: websocket` smoke case: the sweep opens `ws(s)://<gateway>/v1/realtime?model=<alias>`
  with its client key, sends `session.update {turn_detection: null}`, the 24 kHz PCM16
  JFK clip (`service-speech-jfk-pcm24`, the 16 kHz clip resampled once) in about 100 ms
  `input_audio_buffer.append` chunks and `commit`, then `response.create` once the input
  transcript arrived (a manual commit never replies by itself). It passes on a non-empty
  input transcript, `response.done` status `completed`, at least 0.5 s of output audio and
  no `error` event; the JFK regexes and the time to the first audio delta (`perf.ttft_ms`)
  are information. An `error` event after `session.created` is the route's answer and fails the
  case. A close at any point before the reply is done (a drain, a gateway redeploy, a proxy
  drop), a close or `error` before `session.created`, and a refused upgrade are the route being
  unavailable: a transport failure that asks again, never a verdict.

A newer minor may add an API mode. A consumer reader (`read_catalog`) keeps the entry and holds the block as `UnrecognisedApiBlock`, a marker that carries the word and no facts (`RecipeApi.for_choices` raises `TypeError` for it); producers' strict validation still refuses an unknown mode. The future vector holds one such entry.

An option choice that changes any of these facts carries its own complete
block in `option_choices` (`{option, value, api}`); it replaces the base block as
a whole, applied by `RecipeApi.for_choices` the way `with_option_choices`
applies arguments. Only one option of a recipe may carry blocks.

`check_recipe_api(recipe, api)` (`recipe_tooling.qualification.api_checks`, a producer-side check, not in the wheel) is the structural check, run for the base route
and for every option choice against the runtime that choice compiles to: image,
video or audio input conflicts with `--language-model-only` or a
`--limit-mm-per-prompt` of 0 on vLLM; the engine's context argument
(`CONTEXT_ARGUMENTS`, the one table, also used by the memory estimator) must be
present and bound to `context_tokens`, or the block declares an explicit
`max_input_tokens`; an option choice may replace that argument with an integer,
which is then the choice's window; limits cannot exceed the window the variant
serves (`served_context`: the bound setting or the choice's integer; on gr8 at most
the row cap less the engine's guard, `min(window, CAP - guard)` as its shim serves it,
the guard 14 rows with DFlash2 on and 2 x `MTP` otherwise); a variant served below
`context_tokens` states both limits as numbers, because the gateway reads a null or
setting-bound limit as the whole context; a choice that launches a larger window
states it in its own block, or it under-claims; a `default_output_tokens`
argument must exist with an integer value; llama.cpp `--parallel` gives each
request only its slot's share; on vLLM a `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB` (MiB)
or `VLLM_MAX_AUDIO_DECODE_DURATION_S` the recipe sets must equal a transcription
block's `max_file_bytes` or `max_audio_seconds`. An audio block takes no token
checks, and a settings kind serves only its own modes (`KIND_MODES`: generation serves chat, the audio
modes and `realtime`, decision serves `decision`, embedding serves `embedding`, detection serves
`detection`); an embedding or detection block takes no context checks, a realtime block only the `context_tokens` binding. `check_api_models` requires a
selected Model whose display declares each accepted modality together with its
`*-understanding` capability (`INPUT_MODALITY_CAPABILITIES`; `accepted_modalities`
says audio for a transcription block and text for a speech block); a speech block
also needs a Model with the `audio` modality and the `audio-generation`
capability; an embedding block needs one with the `embeddings` modality and the `embedding`
capability; a detection block needs one with the `image` modality and its task's capability; a realtime block needs the capabilities listed above.

Every service recipe whose API mode is not `chat` lists a smoke case on its mode's
endpoint (`MODE_ENDPOINTS` in `qualification/capabilities.py`: `decision` `/systemone`,
`audio_transcription` `/audio/transcriptions`, `audio_speech` `/audio/speech`, `embedding`
`/embeddings`, `detection` `/detect`, `realtime` `/realtime`), or it would pass on `GET /models` alone;
`tests/qualification/test_recipe_capabilities.py` checks it from the API documents. The reverse holds on vLLM: an image, video or audio input the served
Model (the first selection) takes, as modality plus understanding capability,
must be declared unless the launch switches it off (`--language-model-only`, or
a `--limit-mm-per-prompt` of 0 for it; an adapter wrapper's environment switch
counts only as a named `WRAPPER_LANGUAGE_MODEL_ONLY` exemption),
because vLLM loads every input its resolved model class supports; other engines
need a flag or projector per modality and stay case by case. Whether the launch really enables a tool-call
or reasoning parser is not re-derived: `tools/recipes-cli check-recipe-api` asks
`recipe_tooling.qualification.capabilities.serving_capabilities` (runtime arguments, adapter
scripts, kit flags) for every variant. The guard runs all three on every recipe,
on pull requests and nightly; there is no allowlist of gaps.
Read the document through `src/recipe_tooling/qualification/documents.py` (`recipe_api`).

`settings.kind` selects the typed generation, embedding, detection, job or decision shape;
never invent an LLM context length for an artifact job. `interfaces` contains one
OpenAI-compatible HTTP or filesystem job interface. Native decision models use
`POST /v1/systemone`, `openai.systemone` and `decision.probabilities`; use the
`systemone.py` typed requests/responses, preserving native result shapes and
extensions (`tests/recipes/test_systemone_contract.py`).
An engine that answers in Cloudflare's native SystemOne shape (no `id`, `object` or
`diagnostics`; a `noul` answer without `probabilities`) is completed in the recipe's own
container by the one shared `adapters/_shared/decision_response.py`, never by a contract or
gateway change: clef-flash-fp8-transformers-single wraps the creator's server with it, and
clef-2-exlr8-k4-kindlingai-tessera-single runs a front (`systemone_front.py`) that relays
tessera and completes its `/v1/systemone` answers; d3-ultra-nvfp4-enntity-glitter-single runs one before
Glitter (`sparkscore_front.py`), which also turns the engine's `models[].name` list into OpenAI's `data[].id`.
qwen4-35b-a3b-openjev-tu95-pytorch-single runs one before the creator's PyTorch server (`openjev_front.py`), whose `noul`
is a verdict instead of a probability.
These fronts subclass the shared `adapters/_shared/systemone_relay.py` (`Relay` with the engine's address, body limit
and completions, then `run`), as a new front of this kind does, placed beside `decision_response.py` with
`tools/adapter-sources share`.
Detection routes use `POST /v1/detect`, `openai.detect` and `detection.result`: the
check's body is a `DetectionRequest` (a small inline `data:` image is enough) and the
answer must be a `DetectionResponse` (`tests/recipes/test_detection_contract.py`); finding
a real object is the qualification smoke case's job (`DET_*`).
Audio routes have their own serving kinds. `openai.transcription` is the only
check with the `http-multipart` request: `POST /v1/audio/transcriptions` with
string `fields` (at least `model`; also `language`, `response_format`) and one
`file` (`field: "file"`, a package `fixture` path, `media_type: "audio/wav"`),
asserting `transcription.nonempty` (the JSON `text` is non-empty). Use the raw
`qualification/fixtures/jfk-inaugural-10s.wav` (public domain, 10.4 s, 16 kHz)
unless the recipe needs another clip. `openai.speech` is a JSON `http` request to
`/v1/audio/speech` with `input`, `voice` and `response_format: "wav"`, asserting
`speech.audio` (a decodable WAV of at least `MIN_SPEECH_SECONDS` with an `audio/*` content
type; `wav_facts` is the one reader, and a `data` chunk of size 0 or 0xFFFFFFFF means the rest of the body). A kind that an older reader does not know is a hard read failure there,
so a recipe uses a new kind only after the Controller reads this contract
version. Examples: `recipe-audio-serving.json` (`tests/recipes/test_audio_serving_contract.py`).

Contract compatibility: the library's release version is the contract's
semantic version (`CONTRACT_VERSION`). New or changed models and recipes never
change it: publication updates that release in place and records when it was
last updated, and vonk-forge follows the newest release within its contract
major version, so recipe changes never need a vonk-forge release. Nobody sets
the version by hand: publication computes it from the change class of the
schemas and examples since the last release (`tools/contract-version`, see
AGENTS.md), and `_version.py` keeps only `CONTRACT_MAJOR` and its placeholder.
A contract change never names the version it will ship in; the
"Contract change class" check on the PR shows the class it computes. A new field
is born optional and absent when unset: a new required field on an existing
model is breaking.

- **Patch:** a change under `contracts/src` that keeps every schema and example
  byte, such as a fix, a new function or a stricter check in code of a value
  producers already write.

- **Additive (minor):** add an optional field, a model, an enum member or an
  example, or relax a requirement, without changing existing wire requirements. The Controller reads published documents with `read_model` and
  `read_recipe`, which ignore fields they do not know, and identifies each
  document by the `document_sha256` of its published JSON, so an older
  Controller keeps working and picks the field up when vonk-forge upgrades.
- **Closed vocabulary (minor):** a Model display's `capabilities` are the closed
  `CapabilityName` set (`vonk_forge_contracts/shown.py`), each with one
  `CapabilityRole` (understanding, generator or other) that guards read instead
  of parsing names. A new capability is a contract minor release: add the name
  and its role in `shown.py` (a `CapabilityName` member and its entry in one of the
  `_UNDERSTANDING`, `_GENERATORS` or `_OTHER` tuples), and its label, description and category as a
  `CAPABILITY_TEXT` row in `vocabulary.py` (the catalog build fails without it), and use it in
  the same PR: publication computes the minor, the platform's readers keep a capability word
  they do not know, and forge's lock follows at its next routine refresh. Nothing waits, and
  `tools/recipes-cli check-platform-contracts` does not gate capabilities. Authoring refuses a name
  it does not list. A consumer
  reading the index with `read_catalog` (4.9.0 and later) keeps the entry and the
  word as an `UnrecognisedWord`, and so it does with a modality, an alignment, an
  API endpoint, format, tool choice, request placement or reasoning default, or a
  qualification word. An unknown discriminator (`kind`, `mode`) or API token
  `setting` drops the API block instead (the recipe stays); an unknown word in the
  execution document skips the entry. Closed-word lists carry no length cap, so a
  new word never overflows one.
- **Breaking (major, for example `3.0.0`, which moved display text out of the documents, `4.0.0`, which moved a Model's modalities, capabilities and licence into its display, and `5.0.0`, which removed `identity.family` from the Model in favour of the display `lineage`):** remove or rename a field, make one required,
  or change a field's meaning. Raise `CONTRACT_MAJOR` in `_version.py` by one in the
  same PR; the change class check fails a breaking change without it. Making a required field optional also needs
  consumer compatibility evidence if producers will stop emitting it: ignoring
  unknown fields does not let an old reader accept a missing required field.
  Deploy it consumer-first: pin this recipes commit in vonk-forge and release
  it, then merge here (`tools/recipes-cli check-platform-contracts` refuses a major newer
  than the channel's `contract_major`). Controllers on the previous major keep
  following the previous major's release until then.

### Model: the exact files and their capabilities

Reuse an existing exact Model when appropriate. Create a distinct version or
variant record when the underlying model identity changes. Family names and
new versions are data; they do not require new Python classes.

Where a Model sits in the catalog is display, never identity: the Model
document has no family. The Model display's `lineage` places it in the
hierarchy Family (the product brand) → Line (one size and role) → Model (one
vendor release, plus an optional `flavor`) → variant (`variant_kind`: `base`
for the vendor's own released checkpoint, `quantization` for the same weights in
another format or bit-width, `derivative` for different weights such as a prune,
distill or tune; `base_model` names the upstream Hugging Face id, which need
not be in this catalog). `generation` is a facet across Lines. Every quantization,
fine-tune and republished checkpoint of a release carries that release's
lineage, whoever published it; the republisher is the Model's own
`identity.publisher`, and the weight format belongs in `version`, `variant` and
`format`. `display/families/<slug>.json` holds each Family's title and its
Lines' Models; the order of a Line's `models` is its release order, oldest
first; a branded tune of another vendor's model is its
own Family, and a vision, omni, thinking or task checkpoint is its own Model in
its own Line. Reuse an existing Family, Line and Model
(`rg -l '"line": "glm-flash"' display/models/`); add a Line or Model to the
Family file when the release is new. `tools/recipes-cli catalog-hf-model` and
`tools/catalog-github-lfs-model` write it with `--lineage`. A helper (an
encoder, a drafter, a weight part) has no lineage. `tools/recipes-cli check-model-families`
fails a lineage outside `display/families`, a listed Model release no Model
names, a served Model without lineage, and a Family or Line that names a weight
format. Regrouping a Model is a display edit: no
digest, evidence or status moves.

People choose between models, engines and creators, so each choice is explained
once, in display files the site, the Controller and vonkctl show from the signed
index: `about` on every Family (and on a Line only where it differs meaningfully
from the Family's other Lines), `display/engines/<engine>.json` for every
`runtime.engine` word, and `display/creators/<slug>.json` for every creator. A
creator's `owners` lists the source accounts it claims (`github.com/<owner>` or
`huggingface.co/<owner>`, lower case: the account of the repository a recipe
came from); one organisation's or person's accounts on both hosts are one
creator, and the index names each recipe's `creator`. That repository is the
recipe's `provenance.source_reference`, unless a creator publishes the recipe in
their own repository on another creator's kit: then the recipe display's
`origin` names their repository (`https://github.com/<owner>/<repo>`) and its
account is the creator, while `source_reference` stays the kit commit that
kit-pins and the drift watcher read. `origin` is display only, so no digest
moves. An `About`
holds `summary` (what it is; for a creator, who they are and what they publish),
optional `trade_offs` and `differs` (how it differs from the alternatives), and
the `sources` every claim was read from. Write plain words for a non-expert, in
your own words, from primary sources (the engine's repository, the creator's
profile and READMEs, the maker's model card); no marketing, no rankings, no speed
or benchmark figures (speed belongs to measured figures, never to prose),
nothing that goes stale with the catalog (counts, "newest"), only what a
creator's own profile says about them, and names as handles only: organisations
by their org name, no personal real names. By convention (not checked) creators
get no `trade_offs`, and the text uses British spelling.
`tools/recipes-cli check-display-about` fails an added or changed recipe (its
recipe or display file) whose engine or creator account has no display, an account two creators claim, and an
added or changed Family without `about` (`--all` judges the whole library).

Resolve an immutable source identity and enumerate the files needed to load
the model, including configuration, tokenizer, companion data, and license.
For GitHub release assets, bind the numeric release ID and each file's numeric
asset ID; do not use a mutable tag or browser download URL as the source
identity (an adapter's build input is different: it is a release asset URL pinned
by sha256). The `repository` of a `github-release` or `github-lfs` source must be the
repository's current name, because the Controller refuses the redirect a renamed one
answers with (upstream drift reports a renamed repository as missing). This provider supports public, anonymous assets only. For Git LFS
objects in a public GitHub repository, use the `github-lfs` source: pin the
full commit SHA as `revision`, make every file of the Model one LFS object
(`sha256` is the LFS oid, `size_bytes` the LFS size, `path` the repository path
at that commit; no empty files, no split parts, no token), and vendor the
repository's plain git files in the recipe package, where
`check-vendored-upstream` proves them byte for byte. Keep the file
path, SHA-256, and byte size in the Model file manifest. Record actual file
paths, IDs, hashes, sizes, and purposes. Preserve legitimate
empty supporting files with their real empty-content digest. Do not invent
hashes, sizes, capabilities, context limits, or memory measurements.

For a Hugging Face model, `tools/recipes-cli catalog-hf-model` drafts that record. It pins
`--revision` (or the current head), lists every file in the snapshot with its
LFS SHA-256 and size (downloading and hashing small non-LFS files, and refusing
non-LFS files over 16 MiB), and writes a validated
`models/<--version-slug>.json`. It prints the pinned revision, the Model's
`document_sha256` to use in recipe model references, and the total bytes. You
still supply identity, license (`--license-spdx`: an SPDX id or `LicenseRef-<Name>`) and
`--capability` names through its flags (these are written to the Model's display file, not the Model). Review the file list and roles, drop
files the model does not need, and list only capabilities the model supports
before you use the Model in a recipe.

For a `github-lfs` Model, `tools/catalog-github-lfs-model` takes the same
identity, licence and format flags plus `--repository`, a full 40-hex
`--revision`, and one `--role` for each `--path`. It reads each path
anonymously at that commit as a Git LFS pointer, and the pointer's oid and size
become `sha256` and `size_bytes`. A path that is not a pointer (a plain git
file) is refused: vendor it in the recipe package. It never downloads LFS
content, because the Controller verifies the bytes at ingress. `--probe-batch`
adds one batch request per object to confirm it exists; it transfers no bytes.

An upstream shard may be published only as `<name>.part00`, `<name>.part01`,
... (joined by `cat`). The tool recognizes
such a set and writes one file entry for `<name>` with `parts`: each part's LFS SHA-256 and size, while the entry's own `sha256` and
`size_bytes` describe the joined file. Hugging Face cannot know the joined
file's digest, so give it with `--assembled-sha256 <name>=<sha256>` (repeat per
file) or let the tool read it from the repository's `sha256-manifest.txt` when
that lists the file. Without one the tool refuses; it never guesses. A set with
a gap, or whose joined name is also published whole, is refused. The platform
downloads and verifies the parts, assembles the file and installs it as one
ordinary file, so recipes select `<name>` like any other file.

Provider-gated checkpoints may be included. `requires_token` is a retired, optional,
ignored Model field (no writer writes it; a refresh or kit-lock rewrite sheds it, and other documents keep it until rewritten for another reason): preserve the provider's license and access requirements. The Controller keeps
the token in its existing secret store; never embed it in a Model, Recipe,
build context or publication. A configured token does not prove that the account
has accepted terms or received model-specific approval. Verify access separately
and report pending approval accurately; publication is not download readiness.
A pinned Model revision that the provider no longer serves anonymously (404/401/403, or an
unknown access status) is evidence only in the upstream refresh, never a review: the pin is
digest-verified and the Controller's configured token covers gated downloads.

`capabilities` (in the Model's display, with `modalities` and `license`) is the list
of capability names the model supports. Leave out what is unknown. Correcting one
of these facts edits `display/models/<slug>.json` only: no Model or Recipe digest
moves, so no proven recipe is re-run. A source model's vision capability does not prove that every
engine recipe can serve images.

Preserve upstream license terms, territorial notices, and their source links
as information for the user (the display `license.spdx` is an SPDX list id,
`LicenseRef-<Name>` or `NOASSERTION`: `tools/recipes-cli check-display-licences`); a republisher's permissive card metadata does not
replace the original weight licence. License compliance decisions belong to the user;
do not add location setup, territorial admission gates, or tests requiring
Vonk Forge to deny downloads or runs based on geography. A provider may still
require authenticated access to download gated files: preserve those actual
credential requirements and report provider access errors accurately.

### Recipe: a complete way to run those files

Reference exact validated Model documents by the `document_sha256` of their
published JSON (written as `models[].model.content_sha256`), and their file IDs
(`file_id`); do not duplicate their manifests. Every file names every role of the
recipe in `roles`, because each Spark gets the whole model; the values are
`topology.roles[].name`, not the Model file's roles. Model mounts are always read-only.

A selection that mounts every file of its Model, in the Model's order, with one
mount and one `roles` list, is authored as a rule instead of a list:

```json
"file_selection": {"include": "*", "id_prefix": "primary-",
                   "mount": {"target": "/models"}, "roles": ["entrypoint"]}
```

Each file's `id` is `id_prefix` + its Model file id, cut to 64 characters. The rule
is authoring shorthand only: the build expands it against `models/<slug>.json`
(`recipe_tooling.qualification.recipe_source`), and the expanded document, with its explicit
`files`, is the published Recipe whose digest is the `content_sha256`. Tools read a
recipe through `read_recipe_document` (or `qualification/documents.py`), never raw,
when they hash it, validate it or read `models[].files`; writers pass the result
through `authored_recipe`. A subset, a different order or per-file mounts
stay an explicit `files` list. `tools/recipes-cli compact-recipe-files --check` fails a
rule-shaped list; run `tools/recipes-cli compact-recipe-files` to rewrite it (the published
document cannot change).

Every recipe builds its image from a digest-pinned ARM64 base image
(`base_image.digest` is the bare 64-hex digest, without `sha256:`) and a
recipe-owned build context, Dockerfile and patches. Every `FROM` line, including a later stage's, names an image with `@sha256:`; a stage name in `FROM` is refused, as the platform refuses it. The build reaches
only the hosts in `execution.build.network.hosts`; an empty list builds
offline (`--network=none`), so a pip/uv install that can reach an index must
declare the index hosts. An install is exempt with `--no-index`, or when it uses
local targets with `--no-deps` and either all `.whl` files or
`--no-build-isolation`; without `--no-index`, a `-r`/`--requirement` install counts as fetching.
`tests/tools/test_build_network_hosts.py` reads the Dockerfile and the context
scripts its `RUN` lines execute (`bash x.sh`, `python3 x.py`, `source x`, `./x`,
including `cd` and `WORKDIR` and `mods/*/run.sh` loops) and fails when a build
fetches (pip/uv, curl, wget, git clone, apt, npm) with an empty host list, or
when the declared hosts lack what the fetch needs: the PyPI pair by default, the
`--index-url` host, `--extra-index-url` plus the PyPI pair, or a URL target's
own host. A llama.cpp CMake configure (`-DGGML_*`/`-DLLAMA_*`) fetches its web UI
from `huggingface.co` at build time; a shallow clone or archive has no build number, so it
falls back to the bucket's moving `latest`, which a pinned commit may reject. Pass
`-DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF` (the API and `/health` serve
headless). An install that only runs after a failed probe (`python3 -c "import
x" || pip install x`) is not a fetch. Comments, echo/print text, localhost URLs,
`--no-index`/`--offline` and local `.deb`/`.whl` paths are exempt. It is a line
and token reading, not a shell parser: exec-form `RUN`, `bash -c` and computed
script paths are not followed.

A new or changed Dockerfile whose final stage is a plain CUDA runtime/base image that copies a compiled
binary into `bin/` must run `ldd <binary>` and fail on `not found` (ignoring
`libcuda`/`libnvidia`, which the host driver supplies), so a library only the devel stage
had (libgomp for OpenMP) fails the image build, not the hardware start; install the library
with apt rather than disabling creator build options. `tools/recipes-cli check-final-stage-ldd`
checks only Dockerfiles the diff adds or changes; untouched images
are never flagged.

An entrypoint on an NGC image (`nvcr.io/nvidia/{vllm,pytorch,tensorrt-llm}`) must be a shell script
(`#!/bin/sh` or `#!/bin/bash`): the image's `BASH_ENV`/`shinit_v2` selects its CUDA compat driver only when a shell
starts. `tools/recipes-cli check-ngc-shell-entrypoint` (TensorRT-LLM `release` images included) checks an entrypoint whose
launcher or Dockerfile the diff adds or changes, so a base-image switch is judged too.

Include all required local build inputs, patches, entrypoints,
wrappers, and test fixtures. Model weights and container image bytes stay
outside the recipe package.

The image must be buildable by the Controller; publication builds the planned
image on a hosted runner and pins it in the signed index. Each channel's
`validate-recipe-library` (from its recipe-tools bundle) checks the Controller's static source policy over the
build context (no Dockerfile heredocs or `ADD`, digest-pinned
bases, a numeric non-root final user, every URL host in
`execution.build.network.hosts`, no Compose device, host-namespace or bind
settings; put multi-line scripts in vendored files and `COPY` them). For the
launcher rule, the platform's runtime adapter verifies the engine's canonical
launcher in the built image (`/opt/vonk/bin/vllm`, `sglang-serve`,
`exllamav3-serve`, and so on), so the Dockerfile installs your wrapper at that
exact path and `runtime.entrypoint` names it. A launcher for the `ray`
parallelism backend starts Ray, so a build step must check the Ray CLI or
package it uses (`tests/recipes/test_ray_vllm_launchers.py`). When the parent image
has no Ray, install it from a hash lock as described in
[Dependency locks and build-time smokes](#dependency-locks-and-build-time-smokes).
The image workflow lists, in each
run summary, why a recipe has no prebuilt image. Every image builds on a hosted
runner within the build job's 360-minute timeout; there is no exclusion list.

Leave out unused optional fields in a new document. For optional fields with a
`None` default, explicit `null` and omission parse the same, but they are
different bytes: never add or strip a `null` in an existing document. Do not
remove false, zero, empty values or engine-owned JSON nulls as if they were
absent. A document's identity is the `document_sha256` of its JSON (key order
and whitespace aside), so any value change changes it. Keep documents in the
repository's sorted, two-space-indented form. Do not add hand-maintained digests
for files authored in the same change; tooling owns package/source digests.
Recorded upstream artifact checksums remain valid inputs
(`tools/build-catalog-index`, `tests/recipes/test_recipe_packages.py`).

Mirror the creator's recipe: its utilization, context, flags, loader and
topology are the starting point, because it should work. Deviate only after an
observed hardware failure and cite that evidence in the description; an
estimate is never the reason (`tests/recipes/test_creator_memory_restores.py`). A launch
broken for our interface is fixed instead (see Refresh selection and repair).
A quickstart or preset `-c` is a demo value and is not mirrored: a recipe uses the model's native maximum context, while a creator's tuned or measured context is mirrored.

Preserve launch behavior: executable, ordered arguments, environment, topology,
ports, model aliases, resource envelope, and stop timeout. Model targets stay
under `/models`; every distributed role needs selected model files
(`tests/recipes/test_recipe_model_mounts.py`). Multi-node topology derives one connected
fabric with a 200 Gbit/s floor, endpoint withdrawal on rank loss, worker-first
recovery and endpoint-owner-first stopping; do not author contradictory copies
of those derived properties (`RecipeTopology`, `tests/tools/test_contracts.py`).
Declare per-role
unified memory as `peak_bytes` (the most the workload uses while serving; a
higher load-time peak goes in `load_peak_bytes`) plus `reserve_bytes`, and disk as image, artifact,
working (staging plus caches) and safety-margin bytes. Declare `node_count`,
roles and their start order: role counts sum to `node_count`, exactly one role
with count 1 is the `endpoint_owner`, `tensor` × `pipeline` × `data` equals
`node_count`, and `start_order` names every role once. `topology.fabric_ring`
(default false, needs `node_count` of at least 4) declares that the ranks run
where each Spark is cabled only to ranks r-1 and r+1 (a switchless ring) and
reach the others over forwarded TCP; leave it off unless the creator's recipe
proves a ring. Bind tunable
arguments to the corresponding declared settings instead of maintaining two
copies of a default; a `setting` names a non-null `context_tokens`,
`concurrency` or `max_batch_tokens`, or a `settings.knobs` key. Respect the
contract's automatic/unspecified settings;
benchmark request counts are not engine concurrency limits. If a wrapper
hardcodes a setting, align its implementation with the declared setting.

### Sandbox constraints

Workload containers run Docker's default seccomp profile plus the io_uring
syscalls (`io_uring_setup`, `io_uring_enter`, `io_uring_register`) with an
unlimited memlock limit, so io_uring readers and their registered buffers work
without `--privileged`, `IPC_LOCK` or `seccomp=unconfined`; a creator's launch
flags that only served io_uring need nothing more. Follow the creator's I/O
transport as published: the checkpoint load format (`b12x`, `direct`,
`safetensors`), the InstantTensor backend, the PLE and Engram table placement
(`VLLM_PLE_TABLE_MEMORY`, `B12X_DISK_BACKEND`, `engram-config` `table_memory`),
and the image's `liburing-dev` install and "links liburing" build checks, byte
for byte. Do not substitute pread readers, liburing stand-ins or another
checkpoint loader for the creator's io_uring path. Engines that try io_uring and
fall back by themselves (gr8's rowstore, ds4's reader, InstantTensor `AUTO`)
need no switch. Direct GDS (`B12X_DISK_BACKEND=gds`) needs a real nvidia-fs,
which the Sparks lack (`CUFILE_FORCE_COMPAT_MODE` is rejected with cuFile error
5027).
See [b12x disk transports](https://github.com/local-inference-lab/b12x/blob/2cc7f66aaef76a9c7cbb660a1efb865cf3f26c88/docs/disk-embedding-backends.md)
and [InstantTensor backend selection](https://github.com/scitix/InstantTensor#backend-selection).

### Media downloads

A served request can name a web-link (http/https) image, video or audio file, which the
engine downloads into memory, and workloads run without a memory limit. A vLLM or
TensorRT-LLM image therefore runs the shared cap step from `adapters/_shared/` in its final
stage, before its last `USER`, with the interpreter that has the engine. The step reads the
cap from the platform's variable on every fetch; with no variable, the body is read whole.
Engines with their own limit keep it: vLLM from v0.28.1rc0 (`VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`),
TensorRT-LLM from 1.3.0rc15 (200 MiB) and SGLang from 0.5.18 (`media_url_max_file_size_mb`,
64 MiB).

The refresh adds the step when it edits such a Dockerfile. By hand, copy the one
`adapters/_shared/<hash>-<step>` into the build context as `<context>/<step>` (a plain file,
byte for byte), list it under `ours` in the context's `vendored-upstream.json` if that vendors upstream files,
and run it:

```dockerfile
COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py
```

| Step | Engine text it patches | The variable it reads |
| --- | --- | --- |
| `cap-vllm-media.py` | The uncapped `get_bytes` and `async_get_bytes` of `vllm/connections.py` (v0.19 to v0.28.0) | `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB` (MiB) |
| `cap-trtllm-media.py` | The uncapped async loaders of `tensorrt_llm/inputs/utils.py` that `trtllm-serve` uses (1.2.0 to 1.3.0rc14: one `await response.read()`, two `await response.content.read()`) | `VONK_MEDIA_URL_MAX_BYTES` (bytes) |

A patched reader refuses a declared `Content-Length` over the cap, streams at most the cap
plus one byte and raises `ValueError` (HTTP 400) over it. Text the step does not know (an
engine with its own cap, a fork, another release) is left as it is and the step says so in
the build log. `tools/recipes-cli check-media-url-cap` enforces the step (see the guard
repair map).

### TabbyAPI admin routes

The TabbyAPI recipes launch with `disable_auth`, because the platform owns access, and TabbyAPI then admits
every caller to its admin routes, which read local paths a request names, load or unload the model and start
downloads. Each TabbyAPI image therefore runs the shared `patch-tabby-admin.py` (`adapters/_shared/`) on the
unpacked source: `check_admin_key` answers 403 while auth is disabled, and the user routes stay open. The build
fails when the source moves (`tests/recipes/test_tabby_admin_routes.py`).

### Memory: preserve proof, reserve by need

The shared `vonk_forge_contracts.memory_admission.evaluate_memory_admission` owns
admission, explanatory headroom and the 2 GiB platform floor. Every recipe and
option variant, on every role, is checked against an empty target pool: peak plus platform floor fits the
pool (offline a warning; live admission uses real free memory). `reserve_bytes` is informational and is never charged. Offline validation
(`admissible_declaration_warnings`, `src/recipe_tooling/qualification/vllm_memory_fit.py`) charges
one idle host baseline, `ADMISSION_IDLE_USE_BYTES` (130,663,231,488 −
126,600,000,000 idle-available bytes), calibrated on the proven set: the live
Controller admitted proven 120,370,379,081-byte peaks on both Sparks of a dual.
It estimates declaration admissibility; it does not prove live fit, and a mismatch is a warning.

The Controller supplies observed host use, exact commitments, unmaterialized
claims and unknown resident upper bounds to this same function. It does not
assume the historical idle baseline below. Proven recipes are calibration inputs,
never exemptions or candidates for automatic retuning.

A load that uses more than the steady peak and is served from swap declares
`load_peak_bytes` (strictly above `peak_bytes`; `peak_bytes` stays the steady
peak) and `minimum_swap_bytes`. Both are omitted when unset, so existing
documents and digests do not change. Honest numbers only: `load_peak_bytes` is a
measured peak with its citation, or source-backed; a measurement from a killed
run is a lower bound and the recipe says so. `minimum_swap_bytes` is the
creator's stated prerequisite, or the measured swap peak plus the guard margin,
and is never lowered to fit. The contract requires only its shape (`peak_bytes` at
least 1, `load_peak_bytes` above `peak_bytes`, swap only with a load peak). Offline
estimation (`admissible_declaration_warnings`) warns about a load overshoot above the usable part of the 128 GiB swap maximum
(usable = max(0, min(total − max(2 GiB, 10% of total), 90% of total)), integer
percent steps), a `minimum_swap_bytes` below what the overshoot needs (the
smallest whole-GiB total) or above 128 GiB, and warns when the needed swap
exceeds the 64 GiB default (swap size is a fleet-profile setting; a recipe
declares only its minimum). The constants are copied, with citation, in
`src/recipe_tooling/qualification/memory_need/`.

**A.** Use the creator's memory settings and preserve those of every recipe that
passed on real hardware; change them only after a hardware failure, citing it.
A creator's fraction is an absolute amount on the creator's machine: convert
fraction × their total to the same bytes on a Spark (0xSero's 0.9465 of
119.69 GiB is about 0.931 of a Spark's 121.69 GiB).

**B.** New/failing recipes declare, per role, their honest measured peak
(owner, 2026-10-27; the recipes are estimates until the hardware try measures them). It covers selected weights (including drafts), any
absolute KV pool and runtime overhead; that loading floor is a lower bound, and
where hardware evidence shows a role using more, its peak is that measured use
(entrypoint and worker may differ). A content change carries it: the declared
peak is never below the hardware-measured peak (same OS-floor conversion) of the newest
still-Working content it replaces, read from the evidence rows and never from git
(`carried_peaks`); `tools/recipes-cli refresh-upstream` raises to it for every engine, and
`tools/recipes-cli check-recipe-memory-need --base` fails a touched recipe declaring less (the
message names the value to raise to) unless its own content has a measured row. A
role measured above the admission maximum, a row measured under a larger vLLM budget than
the new recipe's, and content that ran other model digests (a weight switch) carry nothing.
The whole-catalog run (no `--base`) lists a lower peak as a `WARNING` and stays advisory
permanently. It is checked for admissibility
on an idle Spark.
A creator's lowest `MemAvailable` is converted against the total memory that creator reports (for example
123.79 GiB usable, not our 121.69 GiB `SPARK_MEMORY_BYTES`), falling back to a Spark's
130,663,231,488 bytes only when the creator reports none, then subtracting the 2 GiB platform OS floor
(`measured_peak_bytes(total - lowest_mem_available)` =
`max(0, total - lowest_mem_available - 2 GiB)`), matching how our own measurements convert to `peak_bytes`.
An engine that sizes itself to the free memory declares the creator's measured peak, not the ceiling it may
grow to; once our sweep measures a serving run, that measured peak wins and `carried_peaks` carries it forward
for every engine (`check-recipe-memory-need --base` fails a touched recipe declaring less). A job recipe whose
request sets the resolution or length declares the peak of the creator's documented default and stays an
estimate (the sweep's post-run sample reads idle, never a job peak, so job recipes record no `measured_memory`
row).
An honest peak that is not admissible is an estimate; the
try decides, so it warns and never blocks. Never shave the number. Before the
first try, compare selected weights per rank plus loading overhead with usable
memory (`per_rank_need`) and record the predicted outcome, and any creator
caveat such as "testing only", in the PR and description. The
estimate rules are calibrated on the proven set. A KV pool holds at least one full-context request,
not declared context × engine concurrency: engines schedule requests within it.
Any sparse-index geometry (DSA, MSA) counts its index cache, and a draft pool if any, in the numbers (`replicated_token_bytes`; on a geometry with typed `recurrent`, inside `token_bytes_by_dtype`).
GLM DSA (sparse-MLA) pools count the indexer cache inside the same pool: bytes per
token are (backbone + MTP layers) × the main record (656 fp8_ds_mla, 400
nvfp4_ds_mla) plus the layers that build an indexer (the full layers of
`index_topk_freq`/`index_skip_topk_offset`, plus the MTP layer) × 132. That
reproduces the creators' logged pools (200,064 tokens in 10.95 GB fp8; 317,312
nvfp4). The derivation is in the
`source` of each geometry in `qualification/memory-inputs.json`.
The estimate warns unless a touched single-Spark recipe bounds KV: an absolute pool
(vLLM `kv-cache-memory-bytes`; SGLang `max-total-tokens`), or a declared
`gpu-memory-utilization`/`mem-fraction-static` whose share of physical memory
plus the margin held beside the engine budget (plus the resident expansion of
geometry pinned to the launch) is admissible on an idle Spark. That margin has one
owner, `budget_margin_bytes` in `src/recipe_tooling/qualification/memory_need/`, from the p90 of the
277 sweep samples (audit 2026-11-01): vLLM 6.2 GB on one Spark and 10.4 GB on
several (measured on 2-Spark runs; borrowed for 3, 4 and 8), SGLang 8.5 GB on one
Spark and 8 GB on several. The loading floor, the inside-budget check and the
SGLang static need keep 8 GB. The estimate's highest admissible utilization is
0.9050 on one Spark and 0.8728 pool-less on several; a creator value above it is
kept and tried, not lowered. It also warns when a touched pool-less vLLM budget
(any Spark count) cannot hold the loaded weights per rank plus the 8 GB
overhead (Engram files and tables read from disk are excluded, and so is the
checkpoint MTP layer on vLLM unless the speculative method loads it) or, where the launch pins cache geometry, one full-context request,
which vLLM requires before it starts. On one Spark it checks a declared SGLang
fraction whether or not `max-total-tokens` caps the pools: its share is
admissible, and the fraction × the idle available bytes holds the selected
weights, their resident expansion and any capped token/state pools. The declared peak covers the same static need plus the 8 GB
overhead (SGLang static need keeps 8 GB). SGLang's base on GB10 is host MemAvailable after CUDA init
(`utils/common.py` is_integrated path), so the calculator charges the Spark's total
memory. When `max-total-tokens` (and, for hybrid geometries, `max-mamba-cache-size`)
caps every pool, SGLang allocates only those pools and the fraction merely gates
remaining memory > 0, so the demand is the static need plus the 8 GB overhead.
This rule is derived from the SGLang source and is uncalibrated: no fully capped
proven run (graph-less, no speculation) backs it, and capped recipes with CUDA
graphs or speculation rest on the 8 GB overhead. A hybrid Model without
`max-mamba-cache-size` is not capped (the Mamba pool grows with the fraction).
An uncapped pool keeps the calibrated fraction × total plus the SGLang margin (8.5 GB on one Spark, 8 GB on several). SGLang derives an omitted fraction at launch, so none is required. Before its
first run, a pool-less vLLM declaration's peak, on one Spark or several, covers
its utilization budget plus the margin, since the Controller reserves the
declared peak (`tools/recipes-cli refresh-upstream` raises a moved document's peaks to that
envelope); once it has run, the measured peak wins over this formula. A
hardware pass records each role's steady use and the launch's vLLM budget in
the evidence's `measured_memory` table, keyed (content, role); it measures the
default launch, so a choice with its own role `memory` (Options) is neither
covered nor raised by it. A launch variant
whose budget is no larger than one a still-Working content was measured under,
with every role within its declared peak, is neither flagged nor raised
(`keeps_measured_peaks`); the sweep measures the default launch. No row means
not measured. A soak (`spark_sweep/soak.py`), which only the owner starts
(`tools/sweep-recipes soak`, 2 to 8 hours; AGENTS.md#owner-windows-soak-and-fault-trials),
samples a serving run's Spark use under a prefix-reusing load and writes rows
only, as a history row with step `soak`, never a verdict record. The merge keeps
each key's larger use, so a cache that fills after the smoke (a demand-zero
prefix store) raises that role's measured peak. Memory an engine gives back
under pressure (a gr8 `kind: spare_ram` cache in the recipe's build context) is
not steady use: such a recipe's soak publishes no row.
Until the content a refresh replaces has a row for every role, a refresh keeps
that proven document's peaks when the move raises no budget, lowers no peak and
no row shows a role above its peak; complete rows then decide alone.
The catalog publishes what hardware measured as the entry's sibling key
`measured_memory` (contract `PublishedMeasuredMemory`, never inside
`qualification`: older Controllers reject unknown status fields and ignore
unknown entry keys). `published_measured_peaks` is the one publish rule: per
role, the evidence row of the exact content, converted once by
`measured_peak_bytes` (use less the 2 GiB OS floor), only while that content is
hardware-proven and only when the row covers every launch variant
(`keeps_measured_peaks`, or a single variant) or measured more than declared.
`measured_peak_bytes` is information; `peak_bytes` is what admission reads. A
measurement above the admission maximum keeps `peak_bytes` at the declared peak
and sets `exceeds_admission_maximum`: the Controller admits on the declaration
and warns. Job recipes are never measured (their sample is taken after the
job). `catalog-measured-memory-v1.json` under the contract examples is the
vector both repositories test against.
`tests/qualification/test_absolute_kv_capacity.py` replays the recorded failures and must
warn on each. `src/recipe_tooling/qualification/memory_need/`
supplies the guard and an informative full-workload calculator. For a
multi-Spark vLLM absolute pool, also set an explicit `gpu-memory-utilization`
startup budget whose fraction of physical memory fits every role peak: vLLM
checks free memory ≥ utilization × total before loading weights.

An absolute pool must also hold one request at the declared context (or the
pinned model default when the engine context is omitted/automatic), including block rounding, packed scales
and per-rank cache layout. Tensor parallelism shards GQA heads but does not
halve replicated MLA latents; vLLM's `decode-context-parallel-size` spreads the cached tokens over that many
ranks, so each rank's need is divided by it. `absolute_kv_warnings` checks every option
combination; the multi-Spark startup invariant precedes the historical-content
waiver. SGLang absolute token pools must hold one context too. TRT-LLM fractional
pools are outside this absolute-pool check. Cache geometry binds configuration
hashes and records padded/hybrid allocation bounds with their sources.
Every geometry names its pinned config's `architecture`, classified as hybrid
or attention in `src/recipe_tooling/qualification/memory_need/`. A vLLM-pinned hybrid geometry
records its Mamba/GDN layers as typed `recurrent` dimensions from that config
(recurrent and attention layer counts, conv channels and kernel, temporal state
elements and dtype, kernel block, and whether the loaded vLLM class supports
prefix-caching mode "all", with its Mamba chunk). vLLM pads each recurrent page
to the attention page, groups layers by the smallest bucket, holds 1, 2 or a
context's worth of pages per recurrent group (prefix caching off, "align",
"all") plus one per speculative token, and takes a whole group block as the
null block; `vllm_hybrid_need` computes that bound from the recipe's prefix
caching, cache dtypes, speculation, block size and TP and ignores any hand
`state_bytes_per_request`, which other engines keep. A hybrid whose vLLM layout
the formula cannot express is named, with its reason, in
`VLLM_UNMODELED_HYBRID`. A geometry with typed `recurrent` may keep a hand per-token
attention bound (`token_bytes_by_dtype`, e.g. a DSA pool's per-token bound) only when `layers`
equals `recurrent.attention_layers`, because the formula spreads that bound over
the attention layers it groups; the validator rejects any other `layers`.
After a pool fails on hardware, keep the creator context if one request at it
fits beside the selected weights and runtime overhead (check the worst option);
otherwise cap the engine context at what fits, cite the failure and disclose the
cap in the recipe description.
Preserve proven recipe bytes; an estimate is never physical acceptance.

The informative workload estimator (not declaration admission) uses
**130,663,231,488 total bytes − 17,179,869,184 bytes
(16 GiB estimator headroom) − 5,012,574,208 measured idle bytes =
108,470,788,096 bytes**. The 16 GiB headroom is this estimator's own planning
rule, a leftover of the host memory guard's removed per-sample MemAvailable bar;
the runtime backstop is the swap-aware guard (vonk-forge
`host_memory_guard_policy.rs`, rules R1–R6; the sweep reads R6's `memory_stall` kill as the recipe's own
memory exhaustion, like `nvidia_allocation_failure`). Idle use is from one Spark's
2026-10-15/16 incident telemetry, **125,650,657,280 bytes idle MemAvailable**,
retained in the calculator's historical source. Runtime
overhead currently uses an **8,000,000,000-byte estimate**, not a measurement. A vLLM
speculative drafter adds nothing beside the budget, however it is loaded: the
worker loads it after its free-memory snapshot and profiles it inside
`gpu-memory-utilization` (sources in `src/recipe_tooling/qualification/vllm_memory_fit.py`), so its
weights count inside the budget like the target's. Pool-less single-Spark runs
with a separate drafter held at most 9.9 GB beside utilization × memory, OS
included. The estimate over this limit
is a **WARNING**, not a rejection: proven singles run utilization-sized pools
above it. Never omit a failing recipe to pass the check.

**C.** Assume an existing recipe works until hardware evidence says otherwise.
Only new or changed recipe documents are subject to the need guard. An exact
`content_sha256` in the committed `historical_documents` snapshot in
`qualification/memory-inputs.json` or in a `qualification/evidence/` record
(evidence is newest-only, so the records of the current content) identifies
existing content, regardless of its qualification outcome. The snapshot's
`historical_sources` records its source commits; it is a content baseline, never
hardware proof. Validation reads these committed identities without Git or remote
refs. Changed content and new ids are checked by the estimate rules (warnings); supplying an old
digest cannot exempt modified recipe bytes or a modified parsed launch. Memory
estimates (the envelope, loading floor, KV pool, startup budget, admissibility and
swap rules) produce **WARNING** lines in `tools/build-catalog-index` and
`tools/recipes-cli check-recipe-memory-need`, and in the PR step summary; on `main` the one
“Memory estimate mismatches” issue lists only estimates that cannot be computed
(missing sourced inputs), never disagreements. The one failing memory check is the carried
measured peak (rule B), judged on touched recipes only (`--base`; the whole catalog
stays advisory). The estimates never fail a build or a PR, rewrite a recipe
or assign a “does not fit” verdict. Qualification status comes only
from `qualification/evidence/` and the shared `derive_status` reducer (`recipe_tooling.qualification.status`). There is
no second pass/failure list in memory inputs; that file contains numerical
geometry, source references and the immutable content baseline only. Preserve all
unrelated recipe bytes.

An unproven declaration the estimate cannot admit keeps the creator's values;
the try decides. Only after a hardware failure repair it by calculated need,
preserving absolute cache requirements and bounding engine allocation (an
absolute pool or an admissible engine fraction), with the failure cited.
`reserve_bytes` is never charged. Preserve proven bytes, calibrate against
hardware passes, and leave unknown or oversized needs unresolved.

Proven recipes are the calibration set. Run
`tools/recipes-cli check-recipe-memory-need --calibrate` without exemptions before changing
an estimator. The catalog loading floor should flag no proven recipe; engines
outside its vLLM/SGLang scope are reported explicitly. A loading floor does not
prove full-context capacity, graph peaks, or runtime fit. Missing full-workload
geometry is an unknown warning, never a hardware failure.

[tests/qualification/test_vllm_memory_fit.py](../tests/qualification/test_vllm_memory_fit.py) retains the
pre-#1612 calibration guard for historical vLLM documents and options on **each
role of each node**, including dual/multi-Spark recipes. Its shared
implementation and constants live in `src/recipe_tooling/qualification/vllm_memory_fit.py`: utilization ×
**130,663,231,488 bytes** + **8 GB** runtime overhead must fit the declared
per-node peak; peak + the **2 GiB platform floor** must fit
the **126,600,000,000-byte idle-available floor**. The 2 GiB floor follows the creators' measured 2-3 GiB of steady free memory; the swap-aware host memory guard (vonk-forge #1936, R1) is the runtime backstop. The 2026-10-15/16 incident also
retains its measured overhead and the lower single-Spark idle-available value above.

[src/recipe_tooling/qualification/memory_need/](../src/recipe_tooling/qualification/memory_need/), exercised by
`tests/qualification/test_single_spark_memory_headroom.py`, shares those constants; its
single-node full-workload estimate is
informative. An absolute vLLM KV pool overrides cache sizing by utilization.
Changed multi-Spark documents use the per-rank demand declaration below;
a changed multi-Spark SGLang document is also checked to fit its sharded weights, resident
expansion and capped token/state pools in `mem-fraction-static` × the lowest idle
available bytes. Its absolute `max-total-tokens` cap must hold one full-context
request, not context × `max-running-requests`: SGLang schedules requests within
it, and the proven Qwen3.8 Flash Next W4A16 dual caps one 262,144-token context
at concurrency 4. A hybrid model's `max-mamba-cache-size` must hold five
state slots per running request (`max-running-requests`); at startup SGLang lowers
`max-running-requests` to slots // 5 and fails below one, so 5 slots serve
concurrency 1 and 20 serve concurrency 4. With speculation the budget also
charges (min(`max-running-requests`, slots // 5) + 1) ×
`speculative-num-draft-tokens` intermediate state slots. Geometry that names a
`runtime_image_digest` applies only to that image. The estimate likewise warns unless a touched multi-Spark vLLM recipe bounds KV
(`tools/recipes-cli check-recipe-memory-need --base origin/main`): an absolute
`kv-cache-memory-bytes` pool that holds one full-context request per rank, or a
`gpu-memory-utilization` whose share of physical memory plus the margin
(10.4 GB) is admissible on an idle Spark, as for a single Spark; its declared peak
covers that envelope. The
pool need not hold context × `max-num-seqs`: vLLM schedules sequences within it.
Sharded weights, that pool and the 8 GB overhead are bounded by idle admission,
not by the 16 GiB planning limit: hardware-proven dual documents run above it.
Existing documents remain unchanged and receive informative warnings.

SGLang profiles loaded weights before applying `max-total-tokens`. A fraction
below the resident model size can therefore produce a negative hybrid-cache
budget even with a short context. For a large hybrid model that fails this way
on hardware, cap both the token
pool and `max-mamba-cache-size`, bound concurrency and disable graphs (or state
in the description why capture stays in the non-static slack), then use a
fraction that permits profiling. Budget the actual capped allocations,
including state padding, index storage, resident weight expansion and runtime
overhead; the fraction alone no longer describes that peak. Tie any geometry
bound to the exact Model identity and test the pinned engine's sizing path with
the old failing inputs. Label estimated overhead and retain physical testing as
an outstanding check. Never raise an uncapped fraction to hide a memory failure.

For a named tool choice that must produce one invocation, use a single native
grammar rather than a repeating triggered tag. Preserve the argument schema's
local `$ref`/`$defs` scope and the engine's automatic/parallel tool handling.
Test the old grammar accepting duplicate calls and the replacement rejecting
them, plus streaming and non-streaming parsing of the resulting native frame.
Keep the serving assertion strict; response deduplication can discard real calls.

vLLM 0.1.dev20133+gb5f995e73, in the B12X base
`sha256:7dc02f162929943ba2e14514066ed2a04bb7e9ed3592d4eb460ebcbb1f8376bd`, builds
its strict DeepSeek V4 tool grammar with a reasoning block even for
`thinking: false`, so a named or required call cannot stop and runs to
`max_tokens`. A `deepseek_v4` recipe on that base sets
`VLLM_ENFORCE_STRICT_TOOL_CALLING=0`
(`tests/recipes/test_deepseek_v4_b12x_named_tool_stop.py`). Newer B12X builds, such as
vLLM 8244d1c4 in base `sha256:03a956544e9f...`, pass `reasoning=False` and need
no setting. The SparkInfer base `sha256:2e077489a83a...` (vLLM 30038602) builds
the same forced-call tag: a recipe on it that declares `T_REPORT` also sets
`VLLM_ENFORCE_STRICT_TOOL_CALLING=0`, or the named call runs twice (#2292). The
test selects a recipe by base digest, and on SparkInfer by `T_REPORT` too.

On GB10, CPU and CUDA allocations share physical memory: CPU/model/sequential/
group offload adds device transitions and can duplicate storage; it is not a
second memory pool. Keep the creator's placement and loader; change them only
after a hardware failure, inspecting the pinned loader as well as steady
inference. A smoke estimate is not full-length capacity or hardware acceptance.

### Multi-Spark memory demand and nonfitting recipes

`recipe_tooling.qualification.memory_need.per_rank_need` reports an optimistic loading floor:
selected weights divided over tensor/pipeline shards, explicit KV bytes, and
8 GB estimated runtime overhead. The complete selected auxiliary weights are
counted once. Engram tables are never memory usage (owner, 2026-10-26): their
files, listed by content digest in `engram_files` of
`qualification/memory-inputs.json`, are excluded for every recipe, from the
per-rank floor and from the single-Spark `calculate_need`. A recipe that
sets a positive `DSV41_CACHE_GIB` row cache is charged that size per Spark,
shared by its ranks. A launch is charged only the weights it loads: a table it
reads from disk (`disk_resident_bytes`, the table tensors' bytes per weights
file summed from its safetensors header; set by `QWEN4EXP_PLE_MMAP`,
`VLLM_PLE_CPU_OFFLOAD` or a `disk` PLE table placement, `additional-config`
`ple_table_memory` over `VLLM_PLE_TABLE_MEMORY`; `shared` and `device` stay
resident) and, on vLLM, the checkpoint's MTP layers
(`speculative_layer_bytes`) are subtracted unless the speculative method loads
them (`mtp`, `deepseek_mtp`, `qwen3_next_mtp`); SGLang keeps counting them. The
8 GB overhead is the fit of the proven set: the tightest proven default launches
leave 8.63 GB (MiniMax M3 eagle3 dual) and 8.66 GB (GLM 5.3 Flash NVFP4 dual),
and the recorded failures need it above -2.25 GB, so any value in
(-2.25, 8.63] GB fits and a higher one would flag a proven recipe. Replicated tensors, graph buffers, recurrent state and loading
expansion may require more. Use source-backed `calculate_need` where its
geometry is available; keep unknown full-workload terms visible.

Calibration separates physical feasibility from planning headroom. The lower
observed idle MemAvailable is **125,650,657,280 bytes** (one Spark, 2026-10-15/16,
retained in `src/recipe_tooling/qualification/vllm_memory_fit.py`). Subtracting the host pressure
floor leaves **108,470,788,096 bytes** for conservative new-document planning;
that policy margin is not proof that an existing recipe cannot execute.

Utilization fractions size adaptive pools; they are not irreducible workload
demand. [vLLM's cache contract](https://docs.vllm.ai/en/v0.19.1/api/vllm/config/cache/)
states that absolute KV bytes override utilization. The
[SGLang memory guide](https://github.com/sgl-project/sglang/blob/main/docs/docs/advanced_features/hyperparameter_tuning.mdx)
separates weights, KV, graphs and activations. Do not count a fraction-sized
pool as a required full-context allocation.

A different number of Sparks is always a different recipe id, never a new
revision of the same recipe: name recipes per topology (`-single`, `-dual`,
`-triple`, `-four`, `-eight` as applicable).
`tools/recipes-cli check-recipe-topology` fails validation when a change alters the
`node_count` of an existing recipe compared with `origin/main`, and the
Controller's catalog sync skips such a revision (`recipe.topology_changed`).

Every Model a recipe selects must exist in `models/` at the pinned content
digest, with every selected file present. `tools/recipes-cli check-recipe-model-references`
checks this over the whole library on every pull request and names the recipe
and the missing Model.

Runtime arguments are ordered data, not shell text. Repeated names keep their
order; an empty string remains an argv token; literal `true` emits a flag and
`false` omits it. `value: null` requires a setting binding. Structured values
render as deterministic compact JSON. The contract bounds argument names at 64
characters, values at 65,536 UTF-8 bytes, rendered argv at 1 MiB and argument
count at 128 (`tests/tools/test_contracts.py`).

Environment entries (a role's `environment` and a choice's `env`) have no count
limit: each name and value is still validated, and the platform's byte budgets
bound the total size when it compiles the recipe (`tests/tools/test_contracts.py`).

Trusted recipe options pass through to the pinned engine even when the
Controller has no label, enum entry, or specialized validator for them. Known
option metadata improves editor help; it is not an exhaustive allowlist. Do
not silently remove an option or replace its value after an engine error.
Preserve structural checks and reject conflicts with platform-owned execution
and security requirements. An unfamiliar option cannot grant host access or
change mount ownership.

The platform supplies engine cache and temporary paths and creates them for
the runtime UID/GID. Recipes must not duplicate or override those defaults.
Keep non-root execution, a read-only root, and declared writable volumes. If an
engine needs an additional invariant, fix the central engine implementation
and exercise actual writes and cache reuse; do not scatter recipe workarounds.
A creator that builds and serves as root can leave build-time artifacts that
only root can read (a helper linked into a `mkstemp` file is 0711); the adapter
gives the runtime user read access to what it prebuilds. The hosted image build
(`recipe-images.yml`) fails an image in which the runtime user cannot read a
shared library (`*.so*` outside `/root`); an image without `find` skips it. The check is
one script, `.github/scripts/check-readable-libraries.sh`, which
[published-images-check.yml](.github/workflows/published-images-check.yml) also runs, by
manual dispatch, on every distinct image the published release pins (images published
before the check existed), without rebuilding: each runner pulls one image at a time,
checks it and removes it. Failing images (by digest, with the recipes using them) become
the one `published-images` issue (`tools/recipes-cli refresh-upstream
--published-images-issue`, only `main` syncs it), closed by the first clean full pass;
a pass that did not finish never closes it. A full pass pulls every distinct image, so run it after the check changes, not nightly.
The check runs as the platform's `10001:10001` (not the image's own USER, which is root in
many Dockerfiles); an image without `find` is listed in the run summary as not checked,
never counted clean.

Model files are mounted read-only and identical files may be hard links to one
cached copy; a creator launcher that refuses linked or read-only files gets an
adapter fix, never a per-install copy.

A distributed launcher exports the engine's host-address variable from `VONK_LOCAL_ADDR` (vLLM: `VLLM_HOST_IP`; SGLang: `SGLANG_HOST_IP`), so
nothing advertises the LAN address; `tests/recipes/test_adapter_rendezvous.py` runs each multi-node vLLM launcher with
faked exec and asserts `VLLM_HOST_IP` equals `VONK_LOCAL_ADDR` (a launcher that cannot run there is listed with a source check); the same test runs each multi-node SGLang launcher as rank 1 and asserts that the environment it execs with carries `SGLANG_HOST_IP` equal to `VONK_LOCAL_ADDR`, checked at exec time (SGLang otherwise binds the default-route LAN address, where the Spark firewall drops a workload's replies and both ranks hang).

A multi-node vLLM recipe that is not on Ray runs vLLM's `mp` executor, which hangs while a peer is alive but
unreachable (a fabric partition, a lost host): rank 0 keeps answering `/health`. Its adapter carries `peer_watch.py`
next to the launcher (`COPY peer_watch.py /opt/vonk/bin/peer_watch.py`, listed under `ours` in
`vendored-upstream.json`), placed from `adapters/_shared/peer_watch.py` (declare it with
`tools/adapter-sources share adapters/_shared/peer_watch.py <adapter>/peer_watch.py`), and the launcher execs the engine through `peer_watch.exec_engine(path, argv)` in place of
`os.execv` (a shell launcher: `exec python3 "$(dirname "$0")/peer_watch.py" vllm ...`). From the platform's
`VONK_PEER_ADDRS` a worker binds a never-accepted beacon on `(VONK_LOCAL_ADDR, VONK_MASTER_PORT)` and execs; rank 0 runs
the engine as a child, holds one keepalive connection (`TCP_USER_TIMEOUT` 9 s) to each peer's beacon and, when one
closes or times out, ends the engine and exits 1, so the platform restarts the group. Without `VONK_PEER_ADDRS` (one
Spark, or a run started before the platform provided it) it is a plain `os.execv`. Engine arguments are unchanged. A
wedged but live peer is not detected. `tests/recipes/test_adapter_rendezvous.py` runs each such launcher and fails one
that bypasses `peer_watch`; `tests/recipes/test_peer_watch.py` fails a launcher without the shared copy and tests the behaviour. Ray
recipes need none: Ray's own health check ends rank 0.

An engine whose wrapper takes its placement from the platform (`ds4`) reads `VONK_RANK`,
`VONK_WORLD_SIZE`, `VONK_LOCAL_ADDR`, `VONK_MASTER_ADDR`, `VONK_MASTER_PORT` and, in rank order,
`VONK_PEER_ADDRS`; the recipe's arguments carry no rank. A wrapper over a creator's launcher maps them onto the
creator's own settings and execs the creator's entrypoint (or, where it refuses a release it did not fetch, does
its remaining steps and execs the engine's), uses the read-only `/models` mounts in place and moves
every `/var/lib/...` path the creator wrote to under `/outputs/cache/<engine>`. A creator option the platform cannot
run (a host daemon) is left out with no option or mention; one it can run is an option
whose first start does the creator's prepare step into `/outputs/cache`. A kit with no Dockerfile that runs an engine's
published image with its settings in `.env.example` declares that image from
compose's `image:` line as an `oci-image` dependency and the Model from `.env.example`; the recipe's environment carries
every active `.env.example` line (compose-only and placement lines excepted), its volume paths under `/outputs/cache`.

A monorepo kit names its subdirectory in `provenance.source_reference`
and the Dockerfile header, and declares the Model from the file that holds its pin (`repo_pattern` for the repository line).

A kit that pins a Model revision other than the catalogued one binds the one catalogued Model through the dependency's
`override` when the two differ only in files the recipe does not select, or only in metadata files (README, model card
images, eval results), even when the recipe mounts them; the reason records the file-level evidence. A code or
configuration difference is never metadata: the recipe then binds the kit's revision, unless the reason shows the changed
field never reaches the engine (the launch sets it, or the engine does not read it). A kit revision the hub no longer
serves binds the catalogued Model the same way, with the comparison against the served head as its reason.

KindlingAI's tessera recipes (`runtime.engine: tessera`) run a creator `recipe.toml` (`tests/recipes/test_tessera_serve_wrapper.py`)
or a v2 model definition (below). Each recipe names its directory with a `recipe` argument; a `recipe.toml` with named `[profile.<name>]` tables
is resolved by tesserax's own hardware filter (GPU count from `--peers`), and a creator profile that is a user's choice
(KindlingAI's `--profile fast`) is an option whose choice passes a `profile` argument, which the wrapper hands on as
`--profile`, so every `profile` value must name a `[profile.<name>]` table of that adapter's vendored `recipe.toml` (a missing one makes every rank exit `unknown profile`; `test_every_profile_a_recipe_passes_is_a_table_of_its_creator_recipe` fails it); the wrapper runs
`tesserax --recipe <dir> --model /models/target serve` (the release in place: nothing is fetched) and adds `--max-model-len` (`CONTEXT_ARGUMENTS`), `--slots` (concurrency), and `--served-model-name`, the
alias, because tesserax answers 404 to any other request `model` (`tests/recipes/test_served_model_name.py`). On several
Sparks it adds `--rank`, `--peers` (each `VONK_PEER_ADDRS` entry at `VONK_MASTER_PORT`) and `--verbs`, the devices of the
platform's `NCCL_IB_HCA` without its `=` prefix and `:port` suffixes (tessera reads `:n` as a GID index); `--moe` and
`--sums` stay in the creator's `recipe.toml`. A `[weights] extra`
repository (a drafter or a speech codec, given as a one-line inline table `extra = { draft = "owner/repo@commit" }`) is a second Model the recipe
mounts at `/models/<name>`: tesserax would fetch it into its recipes cache (`hf/<owner>/<repo>/<commit>`) unless that
directory holds a `.complete` marker, so the wrapper links the mounted files there and writes the marker, and refuses an
extra it cannot read or that is not mounted. The wrapper, `adapters/_shared/d969ab4b-tessera-serve`, reads the inline form, the
`[weights.extra]` table and a profile's `[profile.<name>.weights.extra]` table (read when the recipe passes `--profile <name>`; it adds to the base extras and replaces a name it repeats; the
`recipe.toml` is vendored byte for byte, so it cannot be rewritten) into one map, the way tesserax does; it forwards no KV pool or dtype. Edit it only for a change every such
image should take, because it rebuilds them all (`test_each_tessera_adapter_ships_the_wrapper_its_kit_needs` names the file each kit ships). The test binds each recipe's Models to its `recipe.toml`'s `[weights] hf`
and `extra` pins, with the `[profile.<name>.weights]` of the profile the recipe passes laid over them. A profile whose
weights name another revision (Qwen4's `small`, a smaller n-gram table) is its own recipe and adapter context, never an
option: its kit lock reads that table's `hf` line, because a kit lock binds one Model. What the API claims follows the serving path: batched DFly or MTP-plus-DFlash speculation (`--mtp` with slots > 1, `frontend/serve/src/task/mtp.rs`) and a launch without
`--guided` refuse `response_format`, so `structured_output` is false there (single-rank native MTP or `--draft` DFlash,
batched too since tessera #2376, with `--guided` serves it, and with `--guided` so does speculation over ranks with a draft, as the GLM-5.3-Flash 2x tier launches); a forced
`tool_choice` is a prompt prefix or guide that the chat format's `call_prefix` supports.
A tessera kit from `kindlingai/recipes` (`adapters/qwen/kindlingai-tessera-qwen4-exlr8-single`) gets its own adapter context
with its own `source` and kit lock (the `recipe.toml`'s `[weights] hf` as an `hf-revision`); its Dockerfile copies that
`recipe.toml` to `/opt/vonk/tessera/examples/recipes/<its name>` (a directory of ours when the creator's name has a character the
wrapper's `--recipe` refuses; the test finds the vendored file by that install path), where the wrapper reads it, and the context carries the
`tessera-serve` wrapper byte for byte (`test_each_tessera_adapter_ships_the_wrapper_its_kit_needs`). Its engine image
(`ghcr.io/kindlingai/tessera`, by digest) moves with the published-image follow, which follows the adapter's `FROM`.
A creator who tests their own settings on KindlingAI's weights (bertholomus, `adapters/glm/bertholomus-tessera-glm53f-single`) publishes one
flat `recipe.toml` per machine: it takes the same context and the `d969ab4b` wrapper on any Spark count, because it states its KV pool and
dtype itself and nothing is rendered. Compare it first with every variant of KindlingAI's newest definition, not only the ones we carry
(`kindling_v2.flat_recipe`): the same fields apart from the name and description are a copy, not a new recipe. Mount what tesserax reads for the named manifest (`hub.rs` `exlr8_files`) and check the total against the download size the creator states.
KindlingAI publishes each model as one v2 definition, `<model>/model.json` (a base, variants, components with a ladder of
rungs) with its `<model>/overlays.json` (patches by backend and device architecture, `scoped` by variant, node count and
fabric). An adapter that runs one vendors both files at their kit paths
and lists every selection its recipes launch (their option choices included) in `successor` of `vendored-upstream.json`:
`model` (the kit directory), `variant`, `components` (every component that applies to the variant, each with its rung or
`null` for none) and `nodes`. `recipe_tooling.kindling_v2` merges a selection the way tesserax's resolver does (base,
variant, the selected rungs, then the overlays on the DGX Spark path: backend `cuda`, architecture `sm_121`, fabric `mesh`
on more than one Spark; a retired overlay node ends the walk) into the flat recipe the Spark launches;
`tests/tools/test_kindling_v2_resolve_vectors.py` runs it against tessera's own `resolve-vectors.json`
(`tests/fixtures/tessera-resolve-vectors-<blob>.json`, byte for byte). A kit dependency of such an adapter declares `file`
`<model>/model.json`, and its pattern reads the weights of that model's selections, one `name = "repo@revision"` line
each (`hf` for the main weights, the extra's name for each extra), so a kit lock follows the selection's weights and
refuses a choice that launches other weights under the same name. The refresh and the kit-moved signal judge a change to
the two files by the selections' identity (`kindling_v2.unchanged`: the flat recipe, the variant's status and requirements, the scoped component overrides it matches, and whether a size is measured for the node count) and their `min_tesserax` gates by position (a base or variant gate is a change only when it rose, a removed gate being the lowest; an overlay node's gate, on a node on both paths, only when its text changed, because tesserax skips a node whose gate is unmet; a node that left the path is judged by the identity; a gate that is not `>=X.Y.Z` is a change unless its text is equal)): a change elsewhere in them (another variant,
another machine, card text) moves nothing the recipe runs; a change to a selection, a definition that lost it, or one
that does not read, is a review (the kit-moved signal judges each model alone).
Such an adapter vendors no `recipe.toml`: its Dockerfile installs `model.json` and `overlays.json` at
`/opt/vonk/tessera/examples/recipes/<its name>`, and its Tessera release decides which wrapper it ships
(`test_each_adapter_ships_the_wrapper_its_release_needs_and_checks_it` in `tests/recipes/test_tessera_v2_serve_wrapper.py`).
From 0.8.21 `tesserax ... recipe` prints the selection as a one-variant `model.json` instead of a `recipe.toml`, and only
`adapters/_shared/ef2273c2-tessera-serve` reads that. Its Dockerfile also runs the wrapper with `--check` for every selection the adapter
declares (`VONK_WORLD_SIZE=N` before it on N Sparks): the wrapper renders with the image's own tesserax and has tesserax read the
render back, without a GPU or mounts. That proves the render is produced, in a form the wrapper reads, and that tesserax reads it back: a release
that breaks one of these fails the image build of the refresh pull request, not the start on a Spark. It does not prove the serve flags, or that
the render names the extras the recipe mounts. A refresh that brings an adapter with an older wrapper to 0.8.21 or later makes both edits itself
(`recipe_tooling.tessera_wrapper`): `tessera-serve` moves to that file in `adapter-sources.json`, and the adapter's Dockerfile runs `--check` for every declared selection
after its last build instruction. Every recipe of the context gets the same edits. It is a review that says why when the image names no
Tessera release, or the adapter has another shape: more than one Dockerfile or build stage, the wrapper not copied to one `tessera-serve`
path, a declared selection whose definition is not installed, or something other than image settings after the last build instruction. The refresh pull requests that make this
move all edit `adapter-sources.json`, so they are armed one at a time. An older release ships `adapters/_shared/23f0641a-tessera-serve`.
Its render does not name an architecture (the 0.8.21 wrapper always passes `--arch sm_121`), and from 0.8.15 tesserax gives a machine described
with `--vram-gib` none of its own. So from 0.8.15 that wrapper cannot serve two or more Sparks: the creator's per-rank sizes, filed under
`sm_121`, do not match and tesserax refuses the render (`no measured per-rank size`). On one Spark tesserax refuses a variant with
`requires.arch` and skips the creator's `sm_12*` overlays (sizes, kernel tuning, bars), so a selection that needs either moves to 0.8.21 or later. A launch
passes the selection as `recipe`, `variant` and, when the
variant has components, `components` (`name=rung` for every one, `none` for one not used); an option choice that runs
another variant passes its own `variant`. The wrapper has tesserax render the selection (`tesserax --recipe <dir>
--variant V --component name=rung ... recipe`, with `--gpus N --fabric mesh` on N Sparks) into
`$XDG_CACHE_HOME/vonk-tessera/<name>/` (`model.json`, or `recipe.toml` before 0.8.21), where tesserax refuses a variant, component or
rung it does not have (the wrappers for older releases also compare the render's `# variant:` and `# components:` lines with the
selection asked for), stages the render's extras as above and serves it (`tesserax --recipe <render> --model
/models/target serve`). The render describes a roomy machine (`--vram-gib 1024 --host-gib 1024`), so the creator's fit
estimate, which is computed from the memory free at that moment, never refuses a selection the recipe runs on a Spark,
and the served recipe is the selection's flat recipe (`kindling_v2.flat_recipe`); its KV numbers are the resolver's for that roomy machine,
so a KV model's launch (the base and every choice) passes `kv-dtype`, `kv-cache-tokens`, `max-model-len` and `slots`,
which tesserax applies after the render's (`test_a_kv_launch_passes_every_kv_number`). Each launch runs a selection the
adapter declares and each declared selection is launched (`test_each_launch_runs_a_selection_its_adapter_declares`).
A creator's tesserax kit that is a template, not a kindlingai kit directory, runs its own wrapper and is outside those tests: drowzeys' Kimi-K3.1-Pro k1 four-Spark recipe
(`adapters/kimi/drowzeys-tessera-kimi-k31-pro-q4d-four`, `tests/recipes/test_tessera_q4d_serve_wrapper.py`) vendors his `recipe.toml` (placeholders `MODEL_DIR`, `DRAFT_DIR`,
`CTX`, `SLOTS`, `KVTOK`, ...) and `convert_dense_q8_to_q4.py` under `/opt/vonk/kit/dgx-spark-4x`, and `adapters/_shared/<hash>-tessera-q4d-serve` does what his `start.sh` does: it fills the
placeholders with the same `sed` (the context and slots arguments for `CTX`/`KVTOK` and `SLOTS`, the creator's defaults for the rest) into `$XDG_CACHE_HOME/kimi-k31-q4d-run`, and on a rank's first start runs the converter from the read-only
`/models/target` into `$XDG_CACHE_HOME/kimi-k31-q4d/<VONK_MODEL_REVISION>-<converter checksum>/kimi-k3.1-pro-exlr8-q4d`, in a staging directory beside it (the converter's links are relative, so the staging
directory is at the final depth), checked for resolving links and renamed into place, reused when present; the recipe pins `VONK_MODEL_REVISION` to its primary Model's commit and declares the converted copy as
working disk. The image has neither g++ nor Python, so its Dockerfile installs both and compiles a one-line OpenMP library at build time. `--verbs` takes the first two devices of the platform's `NCCL_IB_HCA`, and only rank 0 takes `--host` and `--port` (as `start.sh` does) and `--served-model-name` (ours). The wrapper is installed at `/opt/vonk/bin/tessera-serve`, the path the tessera engine word requires, and syncs the staged directory before the rename.
1890peachypeachy's GLM-5.3 four-Spark recipe (`adapters/glm/1890peachypeachy-tessera-glm53-four`, `tests/recipes/test_tessera_glm53_spine_wrapper.py`) has no `recipe.toml` either: its `tessera-spine-serve` passes the creator's flags and, at every start, makes the view of links that lays the KFly drafter (its vocabulary, manifest and `drafter/`) over the weights.
tesserax checks no file hash while loading a release (its SHA-256 and checksum checks run only for a `--dense-overlay` with a manifest or a drafter's `target_vocab` override), so the converted dense shards load; only a `--dense-overlay` with a manifest would fail its dense checksum check.
Each further Spark tier of the kit is its own context, because a kit lock binds one Model (`adapters/inkling/kindlingai-tessera-ink2-bit225-single`,
`-bit325-single`, `adapters/qwen/kindlingai-tessera-qwen4-exlr8-single`; `adapters/glm/kindlingai-tessera-glm53f-single` and `-dual`
declare their drafter as a second `hf-revision`, `adapters/glm/kindlingai-tessera-glm53-four` its drafter and vision tower,
the two entries of one `extra` line, as two more). `adapters/fishaudio/kindlingai-tessera-drama3-single` runs Drama 3's `task = "speech"` kit: its Model mounts what tesserax reads for the manifest (`hub.rs` `exlr8_files`: the root `KEEP` files, `manifests/*.json`, each layer's index, K3 and K4 expert files, because the shared expert is at K4) plus `codec/exlr8-codec.safetensors`, which the speech runtime reads from the model directory and the hub selection omits, and not `index-slices/`; its Dockerfile sets `TESSERA_VOICES_DIR` under `/outputs/cache`, because tessera's default is a temporary directory. `adapters/mistral/kindlingai-tessera-nano-single`, `-nano-dual` and `-flash-four` run the Mistral 5 NemoChonk tiers (`mxfp8-tessera`, tesserax 0.8.7 or newer for the native Tekken v15 chat format, and 0.8.10 or newer for `-flash-four` on the Spark, whose sm_121 overlay serves native MTP at depth 2 on an FP8 KV pool; tesserax's mistral5 family wires no vision tower, so `input_modalities.image` is false although the checkpoint has a vision encoder; the format's `call_prefix` serves required and named tool choices); each mounts its whole checkpoint at `/models/target`. `adapters/image/kindlingai-tessera-qwen-image-2-1-single` runs Qwen-Image 2.1's `task = "image"` kit as an `image-job` on engine `pytorch-pipeline`: `job.py` starts the shared wrapper on loopback, sends one `POST /v1/images/generations` and writes the PNG, and the Dockerfile adds Python to the tessera image, which has none. `adapters/yolo/kindlingai-tessera-yolo26-single` runs the YOLO26 `task = "detect"` kits (the five detection sizes and the pose size) from one image, each recipe naming its own kit recipe, and `adapters/yolo/kindlingai-tessera-yoloe-26l-single` the open-vocabulary YOLOE-26L kit with its `[weights.extra] clip` text encoder. The wrapper's `--model /models/target` replaces the kit's `[weights] file`, and tesserax loads a directory only when it holds exactly one `.pt`, so each Model of the shared repository is cut to its one checkpoint file; a detection recipe passes no `max-model-len` or `slots`. Its kit lock is left out for the shared image, because on a revision move a lock rewrite rebinds by repository and revision (`catalogued_model`) and would bind every size to one Model; `test_each_recipe_mounts_the_models_its_creator_recipe_pins` checks each Model holds exactly its kit's `[weights] file`.
A kit directory with no `recipe.toml` has nothing for the wrapper to run
until the creator publishes one.

blaesus's qwengb10 recipes (`runtime.engine: qwengb10`, `adapters/qwen/blaesus-qwengb10`,
`tests/recipes/test_qwengb10_launcher.py`) build the creator's commit from source (no image exists): the engine and its
`q4w_convert` with CMake and CUDA 13.0, the `qwenfront` front end with cargo from its lock. One adapter serves the FP8
and BF16 checkpoints on one and two Sparks, so its pins are the Dockerfile's commit and archive digest and the Models,
not a kit lock (a kit `hf-revision` binds one Model per adapter). Each recipe passes the creator's PLE mode: `--ple-ram`
(table in RAM) for FP8 and for two Sparks, and none for BF16 on one Spark, whose engine reads `ple.bin` from the cache
with O_DIRECT through io_uring (no pread fallback, so it needs a platform that admits io_uring). `qwengb10-launch` always
passes `--no-crc`. On first start it converts `/models/target` into `model.q4w` and `ple.bin` under
`$XDG_CACHE_HOME/qwengb10/tp<N>-r<rank>` (a staging directory renamed into place; the cache belongs to the installation,
so engine and checkpoint never change under it). On two Sparks the rank converts its own shard; rank 0 runs
`qwengb10 serve` and `qwenfront`, rank 1 `qwengb10 worker`, under the adapter's `peer_watch.py`. The devices and GID index
are the platform's: the first `NCCL_IB_HCA` entry (the device holding the fabric address) is `--tp-dev0`, a second one
`--tp-dev1`, and `NCCL_IB_GID_INDEX` is `--tp-gid-index`.
The front end ignores `tool_choice` and `response_format`, so the API lists `auto` only and no structured output.
`patch-image-sources.py` removes the front end's `file://` and bare-path image sources from `frontend/src/vision.rs`
before the cargo build (a security edge: an API request must not make the workload read its own files); such a request
gets a 400 that does not name the path. Only `data:` URIs load, since the creator's front end already refuses http(s)
URLs. The patch fails the build when the source moves.

bonellisystems' Pico recipe (`runtime.engine: dsgb10`, `adapters/deepseek/bonellisystems-pico-four`,
`tests/recipes/test_dsgb10_launcher.py`) builds the kit's dsgb10 engine (`dsgb10_rank`, `dsw_convert`, `engram_pack`)
with CMake and CUDA 13.0 and its `dsfront` front end with cargo from its lock, from the commit and archive digest the
Dockerfile pins; the archive's tree is the image's `/opt/pico`, so the creator's `start.sh` runs byte for byte (the
adapter vendors the same file, which the test runs and the build compares). Its last step, the creator's SSH
supervisor `engine/server/service.sh`, is replaced in the image by `dsgb10-rank`, which starts this Spark's one rank
(and dsfront on rank 0) with the arguments `start.sh` composed. Before that, `dsgb10-launch` does `prepare-weights.sh`'s
steps for its own rank into `$XDG_CACHE_HOME/dsgb10/r<rank>` (staging directory renamed into place), writes the fleet
file from the placement (every ring address of a rank is its `VONK_PEER_ADDRS` entry, every device the first
`NCCL_IB_HCA` entry, `GID_INDEX` the `NCCL_IB_GID_INDEX`, the rank's `ENGRAM_READ_BATCH` by the sysfs model of the drive
holding its cache, as `fleet.conf.example` says), and waits at `start_gate.py` (`VONK_MASTER_PORT + 1`) until every rank
is prepared, because the engine's ring bootstrap gives a neighbour only 600 s. The gate prints only when the set of
ranks it waits for changes, so a stuck peer stops its output and the platform's start stall window ends the start. The recipe environment holds
`start.sh`'s other settings; the hardware hairpin (`USE_HAIRPIN=1`) needs host NIC rules, so the recipe runs the
creator's CPU-relay ring.

1890peachypeachy's looped-reasoning recipe (`adapters/deepseek/1890peachypeachy-loop-pico-four`) is a fork of an earlier commit of
bonellisystems' kit with the same supervisor, converter and packer, so it shares that recipe's `dsgb10-launch`
(`adapters/_shared/pico-dsgb10-launch`) and `dsgb10-rank`. Its image also fetches the loop adapter's GitHub release by sha256 and packs it with the
creator's script; `start.sh`'s `PICO_EXTRA` in the recipe environment turns it on.

MiaAI-Lab's 1214 recipe (`runtime.engine: dsgb10`, `adapters/deepseek/mia-1214-dsgb10-four`,
`tests/recipes/test_dsgb10_mia_launcher.py`) is the same engine and image shape on the kit's default checkpoint
(`DERISKED=0`, declared from `scripts/config.sh` as an `hf-revision` bound to the Model). The kit's `start.sh` is an SSH
fleet supervisor and does not run: `dsgb10-launch` sources the creator's own `scripts/common.sh` and `scripts/config.sh` (vendored
byte for byte; the Dockerfile compares them with the archive's), exports the recipe's arguments and environment, and calls
`load_config` and `build_service_env`, so the engine's and the front end's arguments are the creator's. Its cache paths hold
`WEIGHTS_SUBDIR` (`$XDG_CACHE_HOME/dsgb10/ds41f-1214/r<rank>`), because `resolve_fleet_file` rewrites a fleet file whose weight
paths do not; `LISTEN_ADDRS=auto` needs `ip` in the image. The prepare steps are `prepare-weights.sh`'s conversion, packing and
hash map; its `dsw_convert --plan`, `dsw_verify` and `dsw_load --verify-crc` steps are left out (they check a conversion and a transfer
between hosts; each rank converts its own file from the checkpoint the platform verified at ingress and never hashes it again). The vision encoder (`VISION=1`, the creator's default) runs on rank 0 from the image's hash-locked
torch stack with the kit's vision settings. As in the kit, it starts before the engine, and `dsgb10-rank` starts the engine only once the encoder answers its ping frame (after its warm-up;
its port is open earlier): a CUDA context created after the engine has taken the unified memory fails with out of memory. An encoder that exits or is not warm within the
kit's 60 s ends the rank, and `dsgb10-rank` ends all three processes when any exits (`tests/recipes/test_dsgb10_rank.py`). The creator measures no peak at
16 x 1M: the declared memory is its lowest measured free memory on the first Spark (8.8 GiB under two 40-image requests) plus the
4 GiB n-gram growth, an estimate the hardware try replaces; workers drop the encoder's 0.8 GiB (the low end of the creator's 0.8-1.3 GiB). The `DERISKED=1` weights are another
recipe on this adapter, not an option.
drowzeys' Keys `wo_b` overlay is such a recipe (`deepseek-v4-1-flash-1214-keys-abliterated-drowzeys-dsgb10-four`): it sets
`KEYS_WO_B_SIDECAR` and `WEIGHTS_SUBDIR=ds41f-1214-ablit`, and `dsgb10-launch` then runs the creator's vendored `patch_dsw_wob.py`
(with `crc32c_stdin`, built without `-march=native`) on the staged rank file right after `dsw_convert` and before the rename, so a
killed run leaves a `.partial` that is prepared again. The variable is unset for every other recipe, whose preparation is unchanged.
drowzeys' Keys `o_proj` overlay is the same kind of recipe on the Kimi q4d wrapper (`kimi-k3-1-pro-k1-q4d-keys-abliterated-drowzeys-tessera-four`): a second Model
(`kimi-k3-1-pro-keys-o-proj-overlay-9d31ec4f`, the creator's gated add-on repository, catalogued with its sidecar and `apply_o_proj.py` but not his other scripts) is mounted at `/models/overlay`,
because the manifest's `also` cannot verify files only Hugging Face holds, and the recipe sets `KEYS_O_PROJ_SIDECAR` and `VONK_OVERLAY_REVISION`. With the first set, the wrapper
runs `apply_o_proj.py` (unchanged, with `os.link` replaced by a symlink to the real file, because `/models` is another device than the cache) into
`$XDG_CACHE_HOME/kimi-k31-q4d/<key>/kimi-k3.1-pro-exlr8-ablit` (staged, synced, renamed, reused; the key adds the overlay revision, the immutable commit holding the script and the sidecar) and the converter reads that copy; with it unset nothing changes. The script reads and writes tensors through torch, so the image
installs `safetensors` and the CPU torch from a hash lock (PyPI's aarch64 wheel pulls the CUDA libraries). Its working disk is the stock recipe's plus the rewritten dense shards of layers 10 to 70 (30,827,459,584 bytes, from the Model's file sizes) and the sidecar's copy (the script copies it across devices).

Sybil Solutions' Pico recipe (`runtime.engine: dsgb10`, `adapters/deepseek/sybil-solutions-pico-four`,
`tests/recipes/test_dsgb10_sybil_launcher.py`) follows one launch file of the creator's registry
(`registry/launches/*.json`, cited by blob URL, `whole: true`), which pins the creator's published image (an `oci-image`
dependency) and the checkpoint (`hf-revision`); its `env` block, less the placement keys, is the recipe's environment. The
image is the engine of Picom-code/pico-dgx-ds4 with the creator's patch, built by the creator, so the adapter is `FROM` it
plus the thin layer. `dsgb10-launch` does the same preparation, fleet file and start gate as the other dsgb10 recipes, with the
image's `dsw_convert` and `engram_pack` and the engine repository's `make_hashmap_stdlib.py` (vendored as an `also` file
at the image's engine commit, because the image does not carry it), then hands the creator's `/opt/pico/entrypoint.sh` its
settings (`PICO_RANK`, `PICO_FLEET`, `PICO_TOKENIZER`, `PICO_MODEL_NAME`, `PICO_MAX_CTX`, `PICO_SLOTS`, `PICO_LISTEN`). Ranks
1-3 exec its `rank` step; rank 0 runs `rank` and `front` side by side, as its `serve` step does, with `front` also given a
`--listen` for each host IPv4 address (`serve` passes only `PICO_LISTEN`), and exits 1 when either ends.

tu95's sparking recipe (`runtime.engine: dsgb10`, `adapters/deepseek/tu95-sparking-four`,
`tests/recipes/test_dsgb10_sparking_launcher.py`) installs the creator's prebuilt release bundle by sha256 (its
`DEPLOY_AGENT.md`, whose `RELEASE_TAG` is the kit's `git-ref` dependency), laid out as the creator's git checkout so that its
`engine/server/serve-tp4-ring-cu135.sh` (vendored; the Dockerfile compares it with the bundle's) runs unchanged and the shared
`dsgb10-rank` stands at the path of its last step. `dsgb10-launch` does the preparation, fleet file and start gate of the
other dsgb10 recipes and hands the script its settings (`DSGB10_SLOTS`, `DSGB10_BIG_SLOTS`, `EXTRA_ENGINE_ARGS`, whose `--max-ctx`
comes last and wins). The binaries hold the CUDA 13.5 runtime and need libcuda 620 or newer: on an older host driver the launcher
passes the `cuda-compat-13-5` of the image's CUDA 13.5.1 base as `DSGB10_CUDA_LIB`, as the creator does. The network-card hairpin and
the root-only host tuning stay off. The peaks are estimates: rank 0's from the creator's lowest measured free memory (8.4 GiB, 40
full-size images in one request) less the 4 GiB Engram cache; the workers' is a ceiling, not a measurement: the engine sizes its
session store to leave 6.5 GiB free (`--session-margin-gib`).

bonellisystems' Basalt DP=4 recipe (`runtime.engine: basalt`, `adapters/qwen/bonellisystems-qwen4-basalt-four`,
`tests/recipes/test_basalt_launcher.py`) is the first with `parallelism.data` above 1: four independent engines, each
holding the whole model, behind the kit's default front door (its C++ router, with its Python router as the loopback
sidecar for the multi-pass modes), with no collective traffic between ranks. The image runs the kit's
`build_basalt_cubit.sh` on the Basalt commit it declares (a `git-ref` kit dependency) with the kit's patch, and cubit at
a commit the Dockerfile pins (the kit names none); the build fails when no cubin reports `-> OK (strict -T)`, because
`cubit_sass_opt.py` keeps the stock cubin and exits 0 on every failure. The C++ router is built with the kit Makefile's
flags without `-mcpu=native`, since the image is not built on the Spark that runs it. `basalt-launch` splices each
rank's Q8_0-PLE pack into `$XDG_CACHE_HOME/basalt-q8ple` (a staging directory holding the pack under its final file
name, which names the backend model, renamed into place), runs every rank's engine on `VONK_LOCAL_ADDR` at the kit's
worker port 8091 and starts both routers on rank 0 once every `VONK_PEER_ADDRS` engine reports loaded (bounded; a line
only when the set it waits for changes); the C++ router's `--max-per-backend` is the kit's
`MAX_PER_BACKEND` (112, separate from the engine's `--max-running`; the recipe's default is the kit's 112 slots). The
kit's `SPLIT_PE_PIN` CPU pinning (serve.server on cores 0-4,10-14, its engine child on 5-9,15-19, the C++ router on 0-4,10-14)
runs inside `basalt-launch` (a pinning step that errors is logged and skipped, it never ends the launch); the RDMA KV handoff is not part of the recipe. Rank 0 reaches every rank directly, so it needs a connected fabric (a switch); `fabric_ring` stays unset
until the Controller reads it.

Blackwellboy's one-Spark Basalt recipe (`adapters/qwen/blackwellboy-be-basalt-single`, `tests/recipes/test_blackwellboy_basalt_launcher.py`) takes
the kit and Basalt from their commit archives, applies the kit's `patches/` and runs its `build.sh` steps. The kit starts the server from a config
file (`serve/spark.json`); Basalt turns each entry into the flag of the same name, so the recipe passes them as arguments and `basalt-serve` only
execs `basalt serve`. The four `exp` switches need the kit's patches and its H2 pack: a new kit commit moves the engine commit, the patches, the
pack and that argument together. Its `health_path` is `/props`, the route that waits for the load: `/v1/models` and `/health` answer 200 as soon as
the server listens. The image has no FFmpeg libraries, as upstream's own image has none, so Basalt turns video off.

knapcio's kimi-fast recipe (`runtime.engine: kimi-fast`, `adapters/kimi/knapcio-kimi-fast-six`,
`tests/recipes/test_kimi_fast_launcher.py`) builds the creator's engine (`libkimi_fast.so` and its `kimi_pack_v6`
packer, with make and CUDA 13.0, nvcc 13.0.88) and its `kimi-serve` front end (cargo from its lock) from the commit and
archive digest the Dockerfile pins. kimi-serve loads every weight before its TCP bootstrap, which waits only 30 s for
the other five ranks, so `kimi-fast-launch` first packs its own rank's shard into `$XDG_CACHE_HOME/kimi-fast/r<rank>`
(the creator's `pack_v6` boot, staging directory renamed into place), waits at the dsgb10 recipes' `start_gate.py`
(`VONK_MASTER_PORT + 1`) until every rank is packed, and execs kimi-serve with `KIMI_FAST_PACK_DIR`, under the
adapter's `peer_watch.py`. `--peers` is each `VONK_PEER_ADDRS` entry at `VONK_MASTER_PORT` (rank 0 listens there and
accepts each rank only from its own entry); `--verbs` is `dev0:NCCL_IB_GID_INDEX,dev1` from the first two
`NCCL_IB_HCA` devices (the first twice when it names one), because the engine reads the list only when it holds a
comma. The alias is kimi-serve's `--model-id` (else the model directory's name), and the recipe's concurrency is
`KIMI_FAST_MAX_CONCURRENCY`, which the engine reads; kimi-serve has no flag for it. It enforces neither `tool_choice`
nor `response_format`, so the API lists `auto` only and no structured output.

The four-Spark port (`adapters/kimi/knapcio-kimi-fast-four`, `knapcio/kimi-fast-tp4`,
`tests/recipes/test_kimi_fast_tp4_launcher.py`) is its own recipe and adapter, because its source tree, engine flag set
and Spark count differ. The engine is built with the creator's TP4 `EXTRA_CXXFLAGS` list from `docs/running.md`
section 3. `kimi-fast-launch` packs the rank's TP4 shard with `kimi_pack_v6 --world-size 4 --rank <r>` and the
`tp4_boot_meta.bin` sidecar of the same pass (`--boot-meta`; the sidecar holds per-expert scales and sign masks, the
same on every rank) into `$XDG_CACHE_HOME/kimi-fast-tp4/r<rank>`, passes the drafter to `kimi-serve` with `--draft`
(not packed in) and exports the creator's 512k lossless environment from `scripts/tp4_cluster_start.sh`. Its options
`--turbo` and `--preset 1m` are not offered.

knapcio's ds41-fast recipes (`runtime.engine: ds41-fast`, one image for one, two and four Sparks,
`adapters/deepseek/knapcio-ds41-fast-four`, `tests/recipes/test_ds41_fast_launcher.py`) run his own engine for
DeepSeek-V4.1-Flash-1214 (not a fork of christopherowen's spark-ds41f): `libds41_fast.so` from `make -B lib-cuda` (CUDA
13.0, nvcc 13.0.88) and the zero-crate `ds41-serve` from `cargo build --locked --release`, from the commit and archive
digest the Dockerfile pins. The kit names no weights revision (it takes the Hugging Face head), so the recipe binds the
catalogued head. `ds41-fast-launch` prepares this rank's files into `$XDG_CACHE_HOME/ds41-fast/r<rank>` once (a staging
directory renamed into place): the creator's `export_aux_tables_1214.py --split-engram --cert-int8` has no `--rank` and
writes every rank's Engram tables and INT8 head, so it runs first and the other ranks' files are deleted at once (on four
Sparks the peak is about 210 GB and the steady state about 150 GB; one Spark ends at 507 GB and two at 258 GB each, because
`rank<r>.experts.bin` holds the routed experts the engine reads from the SSD; `working_bytes` declares the peak), then
`pack_model_1214.py --rank <r>` and `export_engram_hash_1214.py` (the packers run in a venv from `requirements.lock`; the
hash exporter imports the creator's `tools/golden_teacher_1214.py`, so `pack/` and `tools/` keep their layout). No
`pack_manifest.json` is made (only the packer's all-ranks pass writes one and the engine reads none). `--peers` is each
`VONK_PEER_ADDRS` entry at `VONK_MASTER_PORT`, whose `+1`..`+3`, `+6`, `+7`, `+11` and `+101`..`+103` the engine takes, so
the start gate sits at `VONK_MASTER_PORT + 4` (one Spark has no peers and no gate); `--verbs` is `dev0:gid,dev1:gid` from
the first two `NCCL_IB_HCA` devices. Rank 0 gets `--tokenizer` and `--bind <host>:<port> --allow-remote-bind`, the others
`--worker`. The launcher exports the settings of the creator's `cluster_start.sh` and the `DS41_ENV` of his example for the
Spark count, with `DS41_MIN_FREE_MIB=3584` on every Spark count (his 3,072 watchdog floor plus the 512 MiB the engine keeps
above it, also on four Sparks since v0.20.4); on one and two Sparks `DS41_TP2_AVG_CAP=auto` fills the memory that is free
at the start with experts and the KV pool grows until 3.5 GiB are left, which is what those recipes declare as their peak,
while the four-Spark recipe keeps the creator's worst reported 4.81 GiB free. `DS41_PREBOOT_COMPACT` (it needs
sudo) and his MemAvailable watchdog are not offered. The context (`DS41_MAX_MODEL_LEN`) and concurrency (`--max-slots`) are
bound to the recipe's settings. The server answers to any request `model` and reports `deepseek-v4.1-flash-1214`; it takes
`tool_choice` only as prompt text and ignores `response_format`, so the API lists `auto` only and no structured output. Four
Sparks need a 200G RoCE switch, so `fabric_ring` stays unset. Three Sparks are not offered: the creator measured them only
as a cable ring.

Blackwellboy's Ocean's 12 recipe (`runtime.engine: janght-cuda`, `adapters/deepseek/blackwellboy-janght-dual`,
`tests/recipes/test_janght_serve_launcher.py`) runs his tuned, prebuilt build of jjang-ai's janght-cuda (`libds41j.so`,
`ds41j_pack`, `ds41j_worker` and the `ds41-serve` front end janght-cuda derives from ds41-fast) on dealignai's JANGHT 3.0
checkpoint at the revision his `install.sh` pins (`HF_REV`, an `hf-revision` dependency of the kit): the pack sizes `janght-serve`
checks are his for that revision, so the Model moves only with the kit. He publishes no source for the build, so the Dockerfile fetches his repository's
codeload archive at the pinned commit by sha256, checks `engine/oceans12-engine.tar.gz` against both the `ARG` digest and his
`engine/engine.sha256`, and installs the four files with his notice and licence texts; `scan-sm121.py --require libds41j.so`
and the ldd guard follow. `janght-serve` mirrors `install.sh` step 4 and `oceans12 start` with `profiles/oceans12-tp2.env`:
each rank packs its own half once (`ds41j_pack --tp 2 --rank <r>` into `$XDG_CACHE_HOME/janght/r<rank>`, staged and renamed into
place, the size `install.sh` checks, with the four tokenizer and config files beside it); the Engram tables are read in place from
the checkpoint's `engram/`. The creator's launcher picks the prompt-reading chunk from the smaller `MemAvailable` of the two
Sparks and gives both ranks the same `DS41J_PREFILL_CHUNK`, so the ranks meet once at `VONK_MASTER_PORT + 1` (`chunk_meet.py`,
rank 0 leads): rank 1 sends its `MemAvailable`, rank 0 picks and answers, and the meeting is also the start gate (the worker's
connection to the head retries for only about 20 s). `--peers` is both `VONK_PEER_ADDRS` entries at `VONK_MASTER_PORT`, the
engine's only port; `--verbs` is the `NCCL_IB_HCA` device names (at most two, no GID: the engine picks it), paired by position.
The context and concurrency are bound to `--max-model-len` and `--max-slots`; the KV pool and served name are fixed arguments.
The creator's lossy trims are off by default (`TRIM_OFF` and `TRIM_ON` 0); his speed mode (0.30 and 0.15) and his image input
(`--vision`) are options, both off by default as his are. The front end has no `response_format` support and forces no tool
call (a named `tool_choice` is prompt text), so the API offers `auto` only and no structured output. The peak on both roles is the 119,200 MB
the creator's launcher wants available for its 8,192-token chunk, which covers what our Sparks measured; image input adds
0.4 GB on rank 0, an estimate from the creator's reading. It is above the admission maximum, so the recipe runs on otherwise
idle Sparks.

1890peachypeachy's Ling 3.3 Flash recipe (`adapters/ling/1890peachypeachy-ling33-flash-four`,
`tests/recipes/test_ling33_hybrid_checkpoint.py`) serves a checkpoint nobody publishes: Xylolabs' NVFP4 experts with the
block-FP8 trunk of inclusionAI's release, joined by the kit's `merge_fp8_trunk.py`. The recipe binds both Models and selects
only the files that step reads (the trunk Model is a component binding). `prepare_checkpoint.py` runs the vendored script on
each Spark's first start with its fixed directory moved to `$XDG_CACHE_HOME/ling33-nvfp4-fp8t` and `os.link` replaced by a
symlink (`/models` is a read-only mount on another device), in a staging directory renamed into place, and builds again when
`VONK_MODEL_REVISION`, `VONK_TRUNK_REVISION` or the script changes; `working_bytes` covers the trunk shards it writes. The
kit's image is a local tag, so the Dockerfile builds its runtime from what `docs/HILLCLIMB.md` names, both `git-ref`
dependencies of the kit: vLLM's own wheel of that commit over the nearest nightly image, and SparkNet with the vLLM plugin of
the creator's Ling 3.2 Flash kit. A refresh that moves either commit also moves its digest `ARG` by hand.

The same creator's Ling 3.2 Flash recipe (`adapters/ling/1890peachypeachy-ling32-flash-four`) is built on tonyd2wild's kit, so
both adapters share the patch step and the launcher (`adapters/_shared/ling32-flash-*`). It adds SparkNet v0.6.0 and the
creator's plugin to tonyd2wild's image; the kit's `launch-v13-reasoning.sh` mounts a patched `protocol.py` the kit does not
carry, so the recipe runs `launch-v12-sparknet.sh`.

amarjeet's ALDRISE recipe (`runtime.engine: aldrise`, `adapters/qwen/amarjeet-qwen4-aldrise-single`,
`tests/recipes/test_aldrise_serve_launcher.py`) runs the kit's Qwen4-35B-A3B-Aldrise native profile: `q4_engine`,
`q4_http` and `libdual_sam_v2.so` from the engine commit the kit's `profiles.sh` declares (`FORK_COMMIT`, a `git-ref`
named `engine` in `kit-lock.json`; the Dockerfile `ARG` carries the commit and its codeload archive digest and is moved
by hand with the lock), built with the Makefile's `sm_121a` in the CUDA 13.0 devel image of the engine's own Dockerfile.
The recipe binds two Models, both `hf-revision` declarations of the kit's manifests: the RadixArk checkpoint at
`/models/target` (the index, shards, `tokenizer_config.json`, `tiktoken.model` and `tokenizer-compat/`, which `q4_http`
falls back to) and the 36 ALDRISE sidecar files of the default `osaq295` pair at `/models/sidecars`, a component binding.
`aldrise-serve` makes a run directory under `$TMPDIR` with a writable copy of `q4_lt_algos_sm121.bin` and the engine
socket, exports `unified_decode.env` with `/release/` rewritten to the sidecars plus start.sh's `Q4_RC20_FP8_QSA=0` and
`Q4_W82_FUSED_SHORTLIST=1` to the engine only, waits for the socket (the platform's start-stall window bounds the load), then serves
`q4_http`; either process exiting ends the other (TERM, then KILL after `STOP_GRACE`, 10 s, as the kit's
`stop.sh`). `q4_http` takes images; `patches/no-local-media-files.diff` removes its `file://` and bare-path sources at build
time (the same security edge as in the next recipe) and the image carries `curl`, which it runs for a web link (100 MiB at most).
The vision profile (`server_ipc.py`) is not offered.

Blackwellboy's The Italian Job recipe (`runtime.engine: aldrise`, `adapters/qwen/blackwellboy-italian-job-aldrise-single`,
`tests/recipes/test_italian_job_aldrise_serve_launcher.py`) runs the kit's K4 profile with vision: `q4_engine` and
`libdual_sam_v2.so` from the engine commit the kit's `setup.sh` pins (`rev=`, a `git-ref` in `kit-lock.json`; the
Dockerfile `ARG` carries the commit and its codeload archive digest), built as in amarjeet's image, then copied onto the
`vllm/vllm-openai` image the kit runs them in (`img=`, an `oci-image` locked to its arm64 manifest), which supplies Python,
torch and transformers for the engine's `server/server_ipc.py`. `patch-image-sources.py` removes that server's `file://`
and bare-path image sources at build time (a security edge: an API request must not make the workload read its own
files), leaving `data:` URIs, base64 and http(s) URLs; it fails the build when the source moves. The recipe binds two
Models, both `hf-revision` declarations of `setup.sh`: the creator's edited checkpoint at `/models/target` (everything
but the verification-only overlay `assets/swiftsb-attn.safetensors`; the engine reads the packed dense sidecar
`assets/q4_dense_qtip_swiftsb_tp1.bin` in place) and the 33 ALDRISE sidecar files of the kit's `tools/cal-files.txt`
(the `osaq10` pair) at `/models/sidecars`, a Model of its own beside amarjeet's 36-file `osaq295` set. `aldrise-serve`
keeps amarjeet's run directory, socket wait and bounded stop, and passes the kit's engine flags, `unified_decode.env`
with the launcher's nine `OVERRIDES`, and `server_ipc.py --preload-vision` with `Q4_REQUIRE_VISION_GPU=1` and
`Q4_PRELOAD_VISION=1` to the server only. The server loads the checkpoint's processor and tokenizer code
(`trust_remote_code=True`) from the pinned Model, offline, with its module cache under `HF_HOME` in `/outputs/cache`.

Blackwellboy's Ocean's 14 recipe (`runtime.engine: aldrise`, `adapters/deepseek/blackwellboy-oceans14-aldrise-four`,
`tests/recipes/test_oceans14_launcher.py`) serves dealignai's uncensored DeepSeek-V4.1-Flash-1214 as published on four
Sparks with ALDRISE Engine DSV41, another engine of the same project. The image builds the engine from the commit the
kit's `install.sh` pins (`ENGINE_REV`, a `git-ref` in `kit-lock.json`; the Dockerfile `ARG` carries the commit and its
codeload archive digest) with the kit's one patch, for `armv9-a` instead of the build host's `-march=native`, and the
kit's table packer whose last disk flush is fatal. The recipe binds two Models, both `hf-revision` declarations of
`install.sh`: the checkpoint at `/models/target` and ALDRISE's draft file at `/models/draft`. `aldrise-serve` runs
`oceans14-launch` under the peer watchdog. The launcher packs this rank's two Engram tables once into
`$XDG_CACHE_HOME/oceans14/r<rank>` (a staging directory renamed into place; about 51 GB, which `working_bytes` covers),
waits at the start gate on `VONK_MASTER_PORT + 1`, exports the engine preset and then the kit's profile over it, and
gives the engine only the addresses of the `NCCL_IB_HCA` devices (`DSV41_ROCE_CIDR`, each as /32, read from their GID
tables), because it otherwise takes every active RDMA port. Its handshake uses `VONK_MASTER_PORT` and that port + 1000.
The engine also runs on a ring of direct cables, but the creator tested only a switch, so `fabric_ring` stays unset.
The peak is an estimate from the creator's lowest free memory. The engine ignores `tool_choice` and `response_format`
and reads no images, so the API lists `auto` only, no structured output and text input.

drowzeys' Amazon Ergo four-Spark recipe (`runtime.engine: tensorfold`, `adapters/amazon/drowzeys-ergo-tfq-tensorfold-four`,
`tests/recipes/test_drowzeys_ergo_tensorfold_launcher.py`) runs the kit's `tf-ergo-cuda` rank engine: the TFQ-3.00 image
installs the creator's prebuilt release bundle by its SHA-256. The wrapper (`adapters/_shared/ergo-tensorfold-serve`)
maps the placement onto the kit's `rank_env`
(`TF_TP_PORT` one above `VONK_MASTER_PORT`, whose port and the seven above it the engine takes; `TF_TP_ROCE_HCA` the
first `NCCL_IB_HCA` device; the rendezvous-derived rank key) and writes `fetch_draft.py`'s draft folder under `$TMPDIR`.
The engine reads a rank's rows of the whole expert files, so nothing is prepared first.
Every rank then waits at `start_gate.py` on `VONK_MASTER_PORT` (the engine's connect timeout is 300 s), and rank 0
starts the kit's front end once its engine logs that it serves, ending both when either ends.

fly9i's spark-engine recipes (`runtime.engine: spark-engine`, `adapters/llm/fly9i-spark-engine`, `-ds41`,
`-ds41-v04` and `-qwen-v04`, `tests/recipes/test_spark_engine_launcher.py`) install the creator's prebuilt release
archive at `/opt/spark-engine`, pinned by the SHA-256 of the release's `.sha256` asset (no kit lock).
`adapters/llm/fly9i-spark-engine` installs the v0.3.32 `cu130` archive (`libexllamav3_ext.so`, hash-locked `cu130`
PyTorch venv, MIT) and serves GLM-5.3-Flash (the `v0.4.x` line no longer serves GLM);
`adapters/llm/fly9i-spark-engine-ds41` keeps the matching v0.3.32 DeepSeek adapter for rollback.
`adapters/llm/fly9i-spark-engine-ds41-v04` installs the v0.4.6 pure-Rust + CUDA 13.5 `cu135` archive
(`LicenseRef-MITNC-1.0`, zero PyTorch/LibTorch at serving time, scanned with `scan-sm121.py --require`) for
DeepSeek-V4.1-Flash-1214, with a hash-locked CPU-only PyTorch venv strictly for the one-time first-start
`export_engram.py` step. `adapters/llm/fly9i-spark-engine-qwen-v04` installs the same v0.4.6 archive for
Qwen3.8-Flash-Next and Qwen4-35B-A3B, with a hash-locked lightweight Python front-end venv (jinja2, tokenizers,
numpy, pillow, av, tiktoken; no PyTorch, LibTorch or Triton). The recipe's `--mode` is the creator's `start.sh` mode
(`qwen` / `qwen4` on `-qwen-v04`). `spark-engine-launch` writes the creator's `spark.env` into
`$XDG_CACHE_HOME/spark-engine` (model mounts, derived files and the prefix caches the creator keeps in the read-only
`$SPARK_HOME/var` under the cache, `VONK_MASTER_PORT` as the engine's rendezvous port, no `NCCL_*`; GLM's RDMA
all-reduce devices on v0.3.32 are the platform's `NCCL_IB_HCA` devices, single-rail when it names one). Workers exec
the creator's `ds41-rank.sh` / `glm-rank.sh`; rank 0 runs its rank script and front end
(`spark-engine ds41-http` on v0.4.6 DeepSeek, `openai_server.py` on v0.3.32 GLM or Qwen3.8-Flash-Next,
`qwen4_server.py` on Qwen4) with the creator's start-script command lines and exits when either ends; one Spark runs
`start-qwen.sh` byte for byte and watches the processes it leaves running. A stop runs the creator's stop script. DeepSeek
ranks first cut their shard (`ds41-shard`, `-mtp`, `-pack`, and on two Sparks `ds41-shard-experts-mx` and
`ds41_experts_s2`) and the Engram hash into the cache (staging renamed into place) and wait at `start_gate.py`. The
Qwen4 overlay recipes run the creator's `qwen4_assemble_recipe.py` with symbolic links instead of hard links, because
the mounts are read-only and on another file system. The front ends answer any request `model`, so the aliases need
no flag; the launch fixes the window, so each API document states `max_input_tokens`.

runtimenoteslabs' one-Spark DeepSeek-V4.1-Flash-1214 recipe (`runtime.engine: spark-engine`,
`adapters/deepseek/runtimenoteslabs-ds41-one-box`, `tests/recipes/test_runtimenoteslabs_ds41_one_box_launcher.py`) runs the
creator's fork of fly9i's spark-engine, which has no release, so the Dockerfile builds the commit it pins (full sha and the
sha256 of its codeload archive) the way the creator's `one-box/1-build.sh` does: rustup 1.100.1, the venv from `requirements.lock`,
`scripts/fetch-deps.sh`'s downloads pinned by sha256, exllamav3 v1.4.9 at its commit (`scripts/build-exllamav3.sh`, sm 12.1) and
`cargo build --release --locked`, then the sm_121 scan of the engine and the exllamav3 library. `ds41-one-box-serve` (installed at `/opt/vonk/bin/spark-engine-serve`, the launcher path the `spark-engine` engine word requires) runs the creator's `engine_env` as written with `ds41-rank.sh 0 <socket>
127.0.0.1 1` and `ds41_server.py --vision off`, binds the recipe's `concurrency` to `DS41_SERVE_STORES` (and the front end's
`GLM53_SERVE_MAX_SEQS`) and `context_tokens` to `DS41_KV_TOKENS`, and derives `DS41_EXPERT_CACHE_HEADROOM_GB` as the creator does
(7.5, or 12.5 above one request). The converted 2-bit shards are mounted at `/models/shards`, and the launcher sets `DS41_CKPT` to the DeepSeek Model's file subset at `/models/target`, from which the engine reads the Engram tables (only the Engram files the index names, or files present); the prompt code comes from that same subset. The creator's `guard.sh` and
`ssd-latency.sh` are not run. The engine sizes its expert pool from the memory left after the KV pool, so the native one-million-token
window (3,200 bytes of KV per token, 3.1 GiB) costs about 370 cached experts against the creator's 32K default. The engine's
`hot_experts.bin` is written into the read-only shard mount, so it is lost without an error and every start is cold.

Enntity's Atlas recipes (`runtime.engine: atlas`, `adapters/glm/enntity-atlas-sparkglm`,
`tests/recipes/test_atlas_serve_launcher.py`) run the creator's published image of a kit when it has one (SparkGLM:
`ghcr.io/enntity/atlas-sparkglm`, by digest) as it is, and the layer adds only `atlas-serve`, `peer_watch.py` and the
non-root user. Each kit pins its own
engine commit, so each kit is its own adapter and image. For SparkGLM the kit lock binds the Models to the checkpoint
and drafter pins of the kit's `start.sh`, and the image's entrypoint, the creator's `/opt/atlas/serve.py`, stays the
launcher:
`atlas-serve` sets its managed-container contract from the platform (`NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` from
`VONK_*`; `FABRIC_INTERFACE` and `FABRIC_HCA` from the platform's `NCCL_SOCKET_IFNAME` and `NCCL_IB_HCA` without
NCCL's `=` and `:port`, every rail listed with `FABRIC_SIBLINGS=0` as `start.sh` passes; the Models at
`/models/target` and `/models/drafter`; `SPARKGLM_PROFILE`, `_MODE`, `_DRAFTER`, `_KV_SHARD` and `SERVED_MODEL_NAME`
from the recipe's arguments, whose values are `start.sh`'s defaults, not `serve.py`'s), runs the creator's `main()` with
its checkpoint and drafter checks, and changes only what the platform owns in what it execs: `--bind`/`--port` (rank 0
serves the Controller's `--host`/`--port`, a worker's own listener stays on loopback), `--max-seq-len` (the recipe's
`context_tokens`, `CONTEXT_ARGUMENTS`), the platform's fabric variables in place of the creator's copies, and
`CUDA_CACHE_PATH` under the platform's cache (the profile names a host mount). A creator command line without exactly
one of the tokens it replaces refuses, and the image build runs `atlas-serve --check` (the creator's `launch()` for
both ranks of every two-Spark profile in the image), so a creator interface change fails the build, not the hardware
start. The creator's `docker run` host settings are left out: `--ipc host`, `IPC_LOCK` and `SYS_NICE` (nothing in the
engine needs them) and `--memory 114g` (the platform sets no container memory limit). SparkGLM's whole footprint is
bounded by the profile's `--gpu-memory-utilization` of the device total (Atlas sizes its KV pool to that ceiling,
lowered, never raised, by free memory: `crates/spark-model/src/factory/build/kv_budget.rs`), a fixed amount on a Spark.
A two-Spark recipe owns its Sparks, so it takes the creator's dedicated-node value through the creator's own switch
(`SPARKGLM_GPU_MEMORY_UTILIZATION`, which `serve.py` puts in place of the profile's).
The profiles' `ATLAS_KDA_FLASH_LIBRARY` path is a switch the engine never opens (the FlashKDA bridge is compiled in:
`crates/spark-model/src/layers/glm5_kda/flash_prefill.rs`), so the image's missing `libatlas_mango_flash.so` is no
fault. Atlas serves `atlas_*` metrics the agent has no parser for, so the recipes declare none.
SparkChonk (`adapters/mistral/enntity-atlas-sparkchonk`, `tests/recipes/test_sparkchonk_atlas_serve.py`) publishes no
image (its `start.sh` builds the runner on the host), so its image is built from the kit's pins: the Atlas commit of
`install/atlas-source.json` fetched as its codeload archive by sha256 and built as `start.sh` builds it, the kit's
front end (`install/run.py`, `serving.py`, `sessions.py`, `completions.py`, `tool_calls.py`, `vision.py`) vendored byte for byte, its `requirements.txt` closure hash-locked at the kit commit's time.
Both are AGPL-3.0-only, so the image labels name the kit and Atlas sources and revisions (NOTICE: Corresponding Source).
`atlas-serve` passes the recipe's `--mode`, `--max-seq-len` (as `--context`) and `--lanes` to the creator's `run.py`
with the Model at `/models/target` and its DFlash2 draft (`--drafter`) at `/models/drafter`, and serves the creator's handler on the Controller's `--host` in place of the loopback
bind of `serving.serve()`; a front end that binds anything else refuses, and the build runs `atlas-serve --check`.
SparkLing (`adapters/ling/enntity-atlas-sparkling` for Ling 3.2 Air, `adapters/ling/enntity-atlas-sparkling-sante` for
LingSante 3.1 Air VL, `tests/recipes/test_sparkling_atlas_serve.py`) is the creator's published image again. The shared
`adapters/_shared/sparkling-atlas-serve` sets the contract of the kit's `start.sh` for its default Spark mode (drafter
and precisions from `serve.py`'s own defaults), runs the creator's `main()`, and moves the kit's two host mounts under
the platform's cache: the CUDA cache and the disk prefix cache, which `working_bytes` covers. LingSante borrows Ling's
drafting layer: its recipe selects the four files `start.sh` downloads for it from the full Ling Model, and at every
start the wrapper runs the kit's `prepare_sante_draft.py` (vendored, because the image does not carry it) with symbolic
links in place of its hard links, which cannot cross mounts. Each context locks the checkpoints its recipe uses
(`models[].id`): `ling`, and for LingSante also `target`, from the kit's `install/checkpoint-sante-nvfp4.json`. The
display carveout stays off: its lock is a host directory, and the default profile gains nothing from it.

Enntity's SparkScore recipe (`runtime.engine: pytorch-server`, `adapters/llm/enntity-glitter-sparkscore`,
`tests/recipes/test_sparkscore_front.py`) runs the creator's published image by digest; its tag names the git trees of
the kit's `install/`, `sparkle/` and `tools/`. The engine is Glitter, a C++ server the platform has no word for, so it
runs under the generic server word. `sparkscore_front.py` runs the image's own `serve.py` up to its exec (the one-time
pack of the checkpoint into `$XDG_CACHE_HOME/sparkscore`, 16 GiB of `working_bytes`; the creator's stamp file marks a
finished pack, so an interrupted one is packed again) and starts the command it names on loopback with the platform's
values appended, since Glitter keeps the last value of a repeated flag: `--host`, `--per-question-context` (from the
recipe's `--max-model-len`, the creator's 32,768), `--max-concurrent` and `--max-body-bytes` (the creator's 32 MiB, which
the relay enforces too, with 413). The build runs the front's `--check` against
the image's `serve.py`. Glitter reports its own confidence (a distance from the uniform answer); the shared completion
replaces it with the contract's, the largest probability. It reads images from data URLs only, so no media cap applies.
Peak memory is an estimate from the engine's allocations (weights, score and vision workspaces at the largest pass, the
8 GiB pack store with its 512 MiB slab pool) plus the 8 GB overhead, since the creator publishes no MemAvailable.

dilolabs' nosia-nano recipe (`runtime.engine: nosia`, `adapters/mistral/dilolabs-nosia-nano`,
`tests/recipes/test_nosia_serve_launcher.py`) runs the image the creator's `compose.yaml` names, in its default 512K profile
(the 1M paged-context build is labelled unqualified by the creator and is not carried). Compose joins the tag from the version
and `NANO_PROFILE`, so `vendored-upstream.json` overrides the tag: set it by hand when Compose names a newer version.
The window is fixed by that build (524,288 positions, no engine argument), so the API document states `max_input_tokens`
and `CONTEXT_ARGUMENTS` has no entry; the session count is `NANO_SESSIONS` (2 to 4 on this build) and the recipe binds
`--sessions` to `concurrency` (`CONCURRENCY_ARGUMENTS`). The engine refuses a non-loopback bind without an API key, so
`nosia-serve` (`--host`, `--port`, `--sessions`) runs it on loopback with its key variables unset (not emptied: an empty
`NANO_API_KEY_FILE` beside `NANO_CLIENT_KEYS_FILE` means something else to it) and puts socat on the platform's address,
discarding socat's output and ending both processes when either ends, as `tensorfold-loopback` does. The final image has no
Python, so the launcher is bash. The engine accepts images (data URLs only), so the recipe API document lists image input.

MiaAI-Lab's NemoChonk Nano recipe (`runtime.engine: nemochonk-engine`, `adapters/mistral/mia-nemochonk-engine-single`,
`tests/recipes/test_nemochonk_serve_launcher.py`) builds the commit its Dockerfile pins (full sha and the sha256 of its codeload archive) as the
creator's `docker/Dockerfile` does, with the Python packages hash-locked at the commit's date. `nemochonk-serve` turns `--max-seq-len`
(`context_tokens`), `--slots` (`concurrency`), `--host` and `--port` into the creator's variables and execs its `docker/entrypoint.sh`, which
supervises the engine and the HTTP server. The PCA draft-head sidecar is built from the checkpoint on the first start, into the cache, and
renamed into place when complete. The recipe environment states the defaults of the kit's `scripts/config.sh` that decide memory, plus
`NC_DENSE_PREFILL_MX8=15` and `NC_MOE_PREFILL_QMMA=1`, which `scripts/start.sh` sets on a Spark and the container entrypoint does not. The cache
pool is shared and does not grow with the slots (16,384 pages of 256 tokens). When prompts still being read have used it up, the scheduler
waits for a free page without end, so `concurrency` times `context_tokens` stays within its 4,194,304 tokens: four full windows, not the
creator's eight slots. A prompt longer than the window also never ends. Peak memory is the creator's resident GPU figure (512K window, eight
slots), plus 64 MiB of score buffer for the longer window, minus 52,021,248 bytes for each slot fewer, plus the 8 GB runtime overhead: an
estimate until the hardware try.

The one-Spark Hy4.1 flash NVFP4 recipes (`adapters/hy4/{myllmbox,tonyd2wild,sojufx}-hy41-vllm-single`) serve RadixArk's checkpoint on vLLM with the
Engram tables read from disk (`engram-config` `disk_offload`), so their table shards are listed in `engram_files`. The checkpoint's own chat template
takes `reasoning_effort` `high` or `no_think` only and raises on any other value; tonyd2wild's and sojufx's templates map the other levels. The smoke
cases `HY_A391_OFF`, `HY_TOOL` and `HY_V_RED` send `no_think` in `chat_template_kwargs`, which every one of them takes. tonyd2wild's kit converts the
four table shards from BF16 to FP8 on the user's machine: the recipe binds RadixArk's Model without those four files and takes them from the Model
`atakans/hy4-1-flash-nvfp4-engram-fp8-*` (binding `engram`, a component), both mounted at `/models`. sojufx's image shares its parts with
the creator's Mistral 5 Nano one, and its reader compiles `engram_disk.c` with the image's gcc into `$TMPDIR` at every start. atakann's two-Spark
recipe (`adapters/hy4/atakann-hy41-vllm-dual`) serves the whole `atakans` Model with the tables in memory.
aakaash9's four-Spark recipe (`adapters/hy4/aakaash9-tensorfold-four`, `runtime.engine: tensorfold`) builds the source tree the kit's `build.sh`
checks and leaves out what describes the creator's switchless ring (the relay, per-cable subnets, the NCCL patch), as our other recipes from ring
kits do; it uses the launcher of `adapters/glm/bizuayeu-sage-tensorfold-dual`. That launcher names the ports in `TF_ROCE_HCA` only, where the kit
sets `TF_TP_ROCE_HCA`, so the engine picks its own ports for the all-gather; the kit's `NCCL_CROSS_NIC=1` is not set either.

vcruz305's Muse Glimmer 1.5 recipes (`runtime.engine: rexl3`, `adapters/llm/vcruz305-rexl3-muse-glimmer`,
`tests/recipes/test_rexl3_serve_launcher.py`) build REXL3's `rexl3-serve` at the commit of the creator's required branch (an unmerged
pull request head; AGPL-3.0, so the image labels name the kit and engine sources) from its codeload archive, checked by sha256, with
the creator's `setup.sh` build: CUDA 13.0 devel, Rust 1.89.0 (the toolchain directory of a digest-pinned rust image, called without
rustup), `REXL3_CUDA_ARCH=sm_121` and `cargo build --release --locked --bin rexl3-serve`. The archive has no `.git` and carries a stale
`.rexl3_commit`, so `REXL3_COMMIT` stamps the binary and the build asserts that `--version` reports it and sm_121. The source's
`.cargo/config.toml` asks for `target-cpu=native`; the image is built on a host that is not the Spark, so `RUSTFLAGS` names `generic`.
The engine serves the platform's address itself: the recipe passes `--host 0.0.0.0` with the engine's `--allow-keyless-network-bind`
(it refuses a network bind otherwise; no proxy is needed). The served name is the engine's `--served-model-name` (it answers 404 to
any other `model`), so the recipe names the creator's pack name there and in `model_aliases`. The window is `--max-model-len`
(`context_tokens`, 262,144: the creator's measured setting, not the model's configured million) and the decode slots are `--slots`
(`concurrency`). The engine parses reasoning (efforts low to xhigh; `enable_thinking` false answers without a block) and tool calls
(auto and none only, several calls a turn). With `enable_thinking` false the engine opens the reply at `to=user`, so the model calls a
tool only when the prompt clearly asks for one: the tool case is `LOW_T_WEATHER` (the creator's own check, `reasoning_effort` low), not a thinking-off one. The API document leaves `structured_output` off because the creator did not test constrained output through
this kit (the engine has a `response_format` route), and the engine has no `/v1/responses`. `/opt/vonk/bin/rexl3-serve` is a
short launcher: the kit's `ulimit -n 65536` (the helper's container sets no open-file limit), then exec of the engine binary at
`/opt/vonk/libexec/rexl3-serve`. The packs
hold a BF16 vision tower, which the kit's own engine commit refuses (it accepts no unknown tensor), so the engine is an `override` in
`vendored-upstream.json`: drop it once the kit names a commit that loads the tower. The engine takes images as data URLs and refuses an
unknown `chat_template_kwargs` key, so the image case is `MIS_LOW_V_RED` (`reasoning_effort` low, no template arguments). Memory is an estimate
from the creator's two-server measurement (the idle free memory less the largest drop after this server starts) until the hardware try measures the peak.

The creator's two-model kit runs two such servers on one Spark. A kit like that is one recipe per server, combined in a profile, never one recipe:
`adapters/llm/vcruz305-rexl3-lfm3` is its LFM3 worker, built like the Muse Glimmer image from the branch the kit follows (`bin/env.sh`,
a `branch` in `kit-lock.json`); the lead is the Muse Glimmer recipe. The same image serves the kit's two workers, LFM3 1.7B and LFM3-VL-2B (`LFM3_VARIANT=vl-2b`, three image flags). LFM3 takes only `on` and `off` as an effort, so its smoke cases use `enable_thinking`.
Liquid AI says LFM3 1.7B can still write reasoning with thinking off, and the engine splits at `</think>` only when the prompt opened the block, so a
thinking-off answer can hold a stray `</think>`: the recipe passes `--default-thinking template` (on) and its answer case is `NEM_REASON`.

vcruz305's DeepSeek-V4.1-Flash-1214 recipe (`runtime.engine: rexl3`, `adapters/deepseek/vcruz305-rexl3-1214-single`, one Spark;
`tests/recipes/test_rexl3_serve_launcher.py`) installs the creator's default engine, the release v0.1.5 binary that his `setup.sh`
downloads, instead of building it: the release's commit is not a commit of the public repository (the tag points at another one), so
the Dockerfile fetches the binary and the release's source archive by their sha256, runs the kit's own `verify_runtime` checks (the
commit, `cuda_arch sm_121`, nvcc and a kernel hash) and `scan-sm121.py --require`, and installs the licence texts of the archive, whose
`.rexl3_commit` it checks. The kit's `BUILD_FROM_SOURCE` path is not carried (its tar call strips a top directory the archive does not
have). The engine commit is the kit's `REXL3_COMMIT` (a `git-ref` named `engine`, its repository named in the declaration because the
kit has no `REXL3_REPO`); the Dockerfile `ARG`s are moved by hand with the lock. The arguments are the kit's `serve.sh` (vision on,
`--no-video`, `--default-thinking template` with `--default-reasoning-effort high`, the four `REXL3_*` variables); the DeepSeek chat
format takes `enable_thinking`, `reasoning_effort` and `preserve_thinking` only, so the API declares `enable_thinking` and the smoke cases
(`M0`, `NEM_A391_OFF`, `NEM_TOOL`, `MIS_V_RED`) send nothing else. The window is the kit's 262,144 with four slots (its one-million-token
setting needs one slot and is not offered). The creator's kit publishes no lowest `MemAvailable`; the peak is taken from the engine's v0.1.5 release notes (the same creator), which record 830.5 MiB
as the lowest free memory of the lighter single-slot, no-vision profile at a full window, so it is the host's memory less that figure and 2 GiB (a lower bound for
four slots and vision), and the display carries the notes' warning that free memory can fall below 1 GiB. The API declares structured output: the engine
enforces `response_format` after the reasoning block, which needs a one-token reasoning close, and this pack's tokenizer has `</think>` as one token.
His two-Spark kit (`2x-dgx-spark`, the 2.84 bpw pack, an `hf-revision` of the kit) has its own adapter, `adapters/deepseek/vcruz305-rexl3-1214-dual`:
the same release binary plus `libnccl2` (the version the engine's own two-Spark profile locks; the kit installs none) and the ibverbs libraries, which the
engine opens by name at run time. Its `rexl3-serve` adds `--tp-ranks`, `--tp-rank` and `--tp-peer` from the platform's placement to the recipe's arguments;
`--tp-peer` is rank 0's address on both ranks (`VONK_MASTER_ADDR:VONK_MASTER_PORT`), because rank 0 listens on it, although the kit's README gives rank 0 the other
Spark's. `REXL3_TP_NCCL_PER_NODE` names the three `NCCL_*` variables the platform sets per Spark, which the engine would otherwise compare and refuse when they
differ. The engine ends both ranks when the group is lost, so no peer watchdog is added. The routed experts are split and all other weights are on both
Sparks, so a rank holds more than half of the pack's GPU weights (the pack's card divides them evenly). The creator publishes no lowest `MemAvailable`; the
peak starts from the engine's own two-Spark reading of a smaller pack (one slot, no vision) and adds the extra weights, the image encoder and the 4,096-row prefill workspace.

vcruz305's Hy4.1 flash recipe (`runtime.engine: rexl3`, `adapters/hy4/vcruz305-rexl3-hy41-single`, one Spark) is built like the Muse
Glimmer image, from the kit's own `REXL3_COMMIT` (an unmerged pull request head). The model knows two efforts, `high` and `no_think`; the
engine answers HTTP 400 to any other effort and to `enable_thinking`, so the API declares `reasoning_effort` as the switch and the smoke
cases are `HY_A391_OFF` and `HY_TOOL` (`chat_template_kwargs` `reasoning_effort` `no_think` and nothing else). Two settings stay unset because the kit
forbids them: `--prefill-chunk` (left out, the engine takes the first chunk that fits from its automatic ladder of 8,192, 4,096, 2,048, 1,024
and 512 rows, and the creator's runs got the top, 8,192; the flag's own limit is 4,096) and `--kv-dtype` (this family has its own compressed KV
and refuses the flag). The engine has no vision tower for the model, so the API declares no images although the pack
holds the tower's tensors. The kit's million-token setting needs one slot and is the option `window`. The memory peaks are 130,663,231,488
bytes minus the 2 GiB floor and the lowest free memory in the kit README's "Memory footprint": 3.5 GiB with four slots under load and 4.2 GiB
with the million-token window.

Blackwellboy's two Qwen4 BE recipes run the kits' pinned upstreams. `adapters/qwen/blackwellboy-be-hibana-single` builds unpatched Hibana at the
kit's `HIBANA_COMMIT`. The engine pins its models by revision in its own source and looks for them in a Hugging Face cache, so the image links those
two cache slots to the model mounts, as the kit's `setup.sh` does: a new engine commit that pins other revisions needs the links moved with it (the
image build checks them). `hibana-serve` runs `hibana serve qwen4 --no-fetch` with the profile, context and batch from the recipe
(`tests/recipes/test_blackwellboy_hibana_launcher.py`). `adapters/qwen/blackwellboy-be-vllm-dual` copies the nine files that claidler's launcher
bind-mounts over the vLLM image to the same places, vendored byte for byte (`also` in its manifest) and checked against the upstream `SHA256SUMS`:
a new vLLM image or launcher commit moves both together.

prestonlogan's NemoChonk Nano recipe (`runtime.engine: hibana`, `adapters/mistral/prestonlogan-hibana-nemochonk-single`,
`tests/recipes/test_hibana_serve_launcher.py`) runs the creator's fork of Hibana (a Python and PyTorch engine, Apache-2.0) with the kit's
`start.sh` install: the fork at `HIBANA_REV` (a `git-ref` named `engine` in `kit-lock.json`) with `uv sync --frozen` of its `uv.lock` (uv
0.13.12 installs the managed Python 3.12 under `/opt/uv-python`, the torch 2.13 cu130 stack), and the b12x kernel library of
local-inference-lab/flashinfer at `B12X_REV` (`kernels`) with the kit's `patches/b12x-plan-query.patch`, vendored byte for byte, reached through
the kit's `PYTHONPATH` shim (only the b12x folder and the two shim files of that archive are kept). Both archives are codeload downloads
checked by sha256; the Dockerfile `ARG`s are moved by hand with the lock. The seven CUDA extensions NemoChonk loads (`kernels/csrc`: the
engine's start-up build list for the target plus the ones its model code loads at first use) are compiled for `HIBANA_CUDA_ARCH` 12.1a in the
image build without a GPU and scanned with `scan-sm121.py --require`; the platform's root is read-only, so `/opt/vonk/bin/hibana-serve`
copies that build into the writable `TORCH_EXTENSIONS_DIR` (`/outputs/cache/torch_extensions`) once and a kernel with no copy compiles at first
use there (nvcc, a host compiler and ninja stay in the image). `hibana-serve` mirrors the kit's `tools/serve.py`: it calls
`hibana.api.server.serve` directly (the `hibana serve` command relaxes the acceptance of drafted tokens), with `--max-context` bound to
`context_tokens` (the creator's `MAX_CONTEXT`, the model's configured million) and `--max-batch` to `concurrency` (`MAX_BATCH`, 12). The recipe
environment is every value of the kit's `tools/engine.env` (`HIBANA_COPY_DEPTH=1` needs `HIBANA_SPEC=8`, so they move together) plus `HIBANA_MODEL_PATH`, `HIBANA_MODEL_ALIAS` (the engine does not check a request's
`model`; it reports this name), `PYTORCH_CUDA_ALLOC_CONF`, `TOKENIZERS_PARALLELISM` and `PYTHONUNBUFFERED`; the kit's privileged cache drop, its
100 GiB MemAvailable gate and its 3 GiB watchdog are not carried, and the host is `0.0.0.0`. The server answers chat completions, completions and
the Anthropic Messages route, takes images as data URLs and refuses `response_format` and a required or named `tool_choice` for this model
(`server.py` `_constraint`), so the API document lists `auto` only and no structured output; reasoning is always on (low, high, max). Memory is the
creator's measurement: the machine peaked at 109 of the 123 GiB the creator reports, which less the 2 GiB system floor is a peak of
114,890,375,168 bytes. The recipe declares 115,630,845,952: that covers this figure and our own measured peak, so it stays until the
recipe changes for another reason.

prestonlogan's Qwen3.8 Flash Next recipe (`adapters/qwen/prestonlogan-hibana-flashnext-single`, the same engine name and the same extension
seeding) builds upstream Hibana at the kit's `HIBANA_COMMIT` with the kit's numbered `patches/`, vendored byte for byte. Its `hibana-serve`
only turns the recipe's `--host`, `--port`, `--max-context` and `--max-batch` into the kit's `HOST`, `PORT`, `CONTEXT` and `PARALLEL` and
executes the kit's own `tools/serve.sh`, which owns every engine setting and runs `hibana serve flashnext --no-fetch`; the recipe environment is
the kit's compose defaults. The engine pins its models by revision in its own source and looks for them in a Hugging Face cache and a
`w3-checkpoints` directory, so the image holds that layout as links to the read-only model mounts (`/opt/vonk/hibana`): a new engine commit that pins
another checkpoint revision needs the link and the Model moved with it. The served model name is the engine's fixed checkpoint id.

Reederey87's Flare recipe (`runtime.engine: flare`, `adapters/glm/reederey87-flare-dual`, `tests/recipes/test_flare_serve_launcher.py`)
builds NVIDIA's Flare (`flare-cli` with the creator's `patches/flare-mixed-prefill-cap.patch`) and the Python export stack (Ignition,
hyperflare-recipes, FlashInfer) from pinned commits and a hash lock; the kit declares each pin in its `recipes/flare-glm53.json`. Flare serves a
core that Ignition exports on both Sparks (about 79 minutes), so `flare-serve` is two explicit state machines. Rank 0 resolves, then serves a
core whose marker names a file of the recorded size, or exports first (at the recipe's own `--max-concurrency`) and writes the marker only after the
export exited 0 and a CPU-only `flare inspect` passed (any doubt deletes the core and exports again). Rank 1 only observes rank 0's two rendezvous ports (serve at
`VONK_MASTER_PORT`, export one above), joins an export it sees and serves what rank 0 serves; an edge outside the tables, a failed export or an
export silent for an hour exits non-zero and the platform's gang restart heals. The core, the prefix cache and the checkpoint's hub-cache view
live under `/outputs/cache/flare`, which the platform's compile-cache key (image, environment with `FLARE_MODEL_REVISION`, arguments) names, so a
refresh starts a fresh export. The development signing key and preparation token are derived at start on both ranks (SHA-256 over a fixed domain
string and the checkpoint revision), public by derivation, nothing committed: the key proves only Flare's core format and signs nothing that is
published; integrity rests on `--verify-weights` and the helper-owned cache. The creator's host operations (systemd, watchdog, power cycle, sudo cache flush,
KV floor gate, `.env` ledger) are the platform's and are left out.

TensorFold 1.3.8 and later refuse ranks on more than one host unless every rank holds the same key
(`TF_RANK_SECRET_FILE` or `serve --rank-secret FILE`): a regular file, mode 0600, 32 B to 4 KiB, identical bytes on each rank.
A multi-host TensorFold launcher at that version exports it. Ours derive a pairing token from the rendezvous address and port
and write it to `$TMPDIR/tensorfold-rank.key`; the link is fabric-only, so this is a pairing token, not a credential
(`adapters/glm/bizuayeu-sage-tensorfold-dual/tensorfold-serve`).

`tools/recipes-cli kit-pins check` applies this rule and the next one to the version each recipe runs (`recipe_tooling.tensorfold`,
their one owner): a release named in the Dockerfile, or the `build.zig.zon` of the engine commit that `kit-lock.json` or the
Dockerfile pins. A commit GitHub does not serve is a notice.

TensorFold 1.4.5 and later refuse to serve a non-loopback `--host` without an API key (a keyless `--unix-socket` is
allowed), and on a loopback or Unix-socket bind answer only a request whose `Host` is loopback or named by
`--allowed-host` (HTTP 403 otherwise). The platform reaches the engine with no key at the run's endpoint address, so a
launcher at such a release runs the engine through the shared `adapters/_shared/tensorfold-loopback`
(`/opt/vonk/bin/tensorfold-loopback ENGINE serve MODEL ARG...`; the image installs socat): the engine serves on a new
socket in `$TMPDIR/tensorfold-http` (mode 0700; the engine refuses a directory others can write) with the endpoint
address from `$VONK_RUNTIME_SPEC` as `--allowed-host`, socat listens on the recipe's `--host` and `--port` and forwards
each connection unchanged, and either process ending ends the other. socat's output is discarded: during the load each
readiness probe is a refused connection, and a line per probe would count as load progress for the start-stall guard;
the supervisor writes one line only when socat ends first. Ranks above 0 serve no HTTP and only take `--host 127.0.0.1`. Every caller
reaches the engine as a loopback peer, so the routes it keeps for a local caller when it has no key (request cancel,
prompt-cache flush, deleting saved state) accept them; the display text says so (`adapters/llm/ashhart-tensorfold-single`, `adapters/glm/bizuayeu-sage-tensorfold-dual`,
`tests/recipes/test_tensorfold_loopback.py`). A creator's patch may instead let the engine serve an open listener without a key:
that recipe sets `TENSORFOLD_ALLOW_OPEN_LAN=1` in `runtime.environment`, which the check accepts only while a patch in the build
context adds the variable, since the stock engine has none (`adapters/llm/mia-muse-glimmer-1-5-tensorfold-single`).

Bind generated rank/vision/model views to their checkpoint and engine inputs,
reuse complete cached work and rebuild malformed/interrupted output
(`tests/recipes/test_tony_tensorfold_cache.py`, `tests/recipes/test_prewarm_cache_seed.py`).

Artifact jobs receive their declared files under `/inputs`, plus
`/inputs/manifest.json`, and write their outputs under `/outputs`. Read
the manifest with the platform's `RecipeJobInputManifest` Pydantic model and
select files by their declared slot. Do not assume the input directory contains
only the prompt. Reject undeclared files and unsafe paths; preserve valid file
names, including uppercase names. The three native LTX adapters bundle the same
`vonk-agent-protocol` wheel as the Controller and install it in the image. When
changing this shared contract, rebuild that wheel from the platform's
`agent_protocol` source, replace all three adapter copies, and run the actual
manifest-producer-to-adapter tests before rebuilding the catalog.

### Job output staging

`/outputs` is a writable artifact root with platform-owned `tmp/` and persistent
`cache/` entries, not an empty working directory. Keep incomplete artifacts in a
unique directory under `/outputs/tmp`; generate and validate there, then
`os.replace` each final file into `/outputs` on the same filesystem. Create it
with `tempfile` defaults (the platform sets `TMPDIR=/outputs/tmp`); never pass
the output root as `dir=` or make directories in it. Start upstream processes
with `cwd` in that scratch, never an image path: the image is read-only, and
libraries write cwd-relative temp files (moviepy's mux audio). A killed job runs no
cleanup, and any non-file entry left there fails output collection. Export only
plain files matching signed output slots. Clean up only the scratch directory
you created; preserve caches, other scratch and existing final output on failed
generation, validation or rename. Retries may retain all those entries.
`tools/recipes-cli check-job-scratch` refuses added output-root scratch and image working directories.
`tests/recipes/test_adapter_output_staging.py` rejects output-root emptiness checks in our own adapter files and
exercises atomic publication, killed jobs, failures and retries with retained entries.
`tests/recipes/test_job_writable_paths.py` catches cache/lock/temp/workspace writes into image paths.
For every adapter, `tools/recipes-cli check-writable-state-env` refuses an added Dockerfile `ENV` that points under `/state` (the image's read-only HOME) unless the platform owns that name; put writable state under `/outputs/cache` or `/tmp`.

A delivery-only retry observes a durable exit receipt and retained outputs; it
cannot launch a second process. Missing local evidence does not authorize a
rerun. These are platform lifecycle rules, not extra Recipe fields; the pinned
implementation evidence is [job receipt persistence](https://github.com/CarstVaartjes/vonk-forge/blob/486f7ff1e6dedb2b77d03bee36c8120e8bc5d1c6/rust/crates/vonk-agent/src/oci/jobs.rs)
and [delivery retry dispatch](https://github.com/CarstVaartjes/vonk-forge/blob/486f7ff1e6dedb2b77d03bee36c8120e8bc5d1c6/rust/crates/vonk-agent/src/executor/jobs.rs).
The output collector excludes platform-owned scratch/cache entries; see its
[pinned implementation](https://github.com/CarstVaartjes/vonk-forge/blob/486f7ff1e6dedb2b77d03bee36c8120e8bc5d1c6/rust/crates/vonk-agent/src/executor/jobs/outputs.rs).

### Job options

- An option is a typed knob bound to exactly one runtime argument; it is never a
  field in a JSON input.
- A role is a slot: each image, video or audio role is its own slot, and the adapter
  selects files by the manifest's slot (`/inputs/manifest.json`), not by a path in
  JSON.
- Files in one slot are ordered by file name, so a slot whose order matters says so
  in its description (`1-scene.png`, `2-face.png`).
- JSON is for payloads only. A slot that accepts `application/json` must be in the
  named payload set in `tests/recipes/test_media_types.py` (guard "JSON input slots are
  payloads"), with a reason; adding one needs the owner's approval.

### Tool calling, reasoning and images: claim only what the launch serves

vLLM, SGLang and TensorRT-LLM parse tool calls and reasoning only when the
launch passes the parser. A recipe follows its playbook or kit: if upstream
passes the flags, carry them (`--enable-auto-tool-choice` with
`--tool-call-parser` on vLLM, `--tool-call-parser` on SGLang, `tool_parser` on
TensorRT-LLM; `--reasoning-parser` or `reasoning_parser` for reasoning); if it
does not, its display must not tag `tool-use` and its qualification
`smoke_cases` (`qualification/recipes/<slug>.json`) must hold no tool case,
because the engine answers HTTP 400 or returns the raw `<tool_call>` text in
`content`. A reasoning model served without a reasoning parser uses the
`A323_UNPARSED`/`A391_UNPARSED` case; use its actual functional and quality
assertions rather than assuming that every kind of leaked markup is allowed. A Model made only to translate uses
`MT_EN_DE` (one sentence with the creator's own prompt) instead of an arithmetic case. Image cases need a
multimodal recipe, and the other way round: an added recipe, or a recipe whose api document turns
`image` input on for its default launch (an opt-in option does not count), needs a smoke case whose request sends an image (`V_RED`, an OCR,
detection or decision image case); `tools/recipes-cli check-image-smoke-case` judges those; any other edit or refresh of an existing recipe passes. When a kit's or base image's entrypoint injects the flags from
inside the image, or the engine enables a parser by itself for the model type (gpt-oss
on vLLM and TensorRT-LLM), record them with their source in
`qualification/kit-engine-flags.json`.
`src/recipe_tooling/qualification/capabilities.py` derives all of this and
`tests/qualification/test_recipe_capabilities.py` fails CI when a recipe's tags or smoke cases
disagree with its launch. The same test checks each smoke case's request
`tool_choice` (`named` for `T_REPORT`, `MIS_T_REPORT` and `MIS_LOW_T_REPORT`, which force one
function; `auto` for `T_PRODUCT`, `NEM_TOOL` and `LOW_T_WEATHER`; a case with tools and no
`tool_choice` is `auto`) against the recipe's `api` `tools.tool_choice`: when that
list is non-empty it must hold the case's class (`auto` and `none` are always
honoured; a route with tools `none` takes no tool case), or the engine refuses the forced choice with HTTP 400 (a TensorFold
backend without a grammar does). Use a case that sends a listed choice, or list the choice only when
the engine enforces it. An SGLang recipe with `--reasoning-parser inkling`
copies and runs the shared `inkling-forced-tool-grammar.py` build patch, so a
required or named tool choice is one call; without it the reasoning wrapper
defers the grammar past Inkling's first call and forces a second
(`tests/recipes/test_inkling_sglang_forced_tool.py`).

An SGLang reasoning recipe that names a `chat-template` serves it as a
repository file `COPY`ed into the image, so the thinking switch can be checked.
Its `add_generation_prompt` branch must honour `enable_thinking is defined and
not enable_thinking`: SGLang forces its reasoning parser from that branch, and a
creator template that always opens `<think>` leaks `</think>` into `content`
when a request turns thinking off (`tests/recipes/test_sglang_reasoning_template_toggle.py`).
The same rule covers a vLLM recipe with `--reasoning-parser glm47` that serves a
repository template. Its vendored template is the Model's own `chat_template.jinja` (sha256 from the Model document)
plus only the thinking-switch line, so a model refresh that changes the template
turns the suite red. A template baked into a vLLM image is not checked statically;
hardware covers it.

### Options: user-selectable runtime variants

When users can reasonably choose between ways to run the same weights, declare an
`options` list instead of publishing near-duplicate recipes.

| Field | Rule |
| --- | --- |
| option `name` | Lowercase identifier starting with a letter (`^[a-z][a-z0-9_-]*$`, so `ctx-128k`, not `128k`), unique in the recipe. |
| option `label`, `help` | What the user sees in the web select and `vonkctl`; say what changes and the trade-off. |
| `choices` | 2 to 16 fixed named values. There are no free-form values. |
| choice `value` | Same identifier form, unique within its option. |
| choice `label`, `help` | Shown next to the value; state measured or upstream-documented effects only. |
| choice `default` | Exactly one choice per option is `true`. It applies whenever the user does not choose. |
| choice `args` | Literal runtime arguments (`name` and `value`, never a `setting` binding). |
| choice `env` | Environment variables as `{NAME: value}`. |
| choice `memory` | Optional `{role: memory block}` (the same block as a role's `resources.memory`): that role's whole envelope for this choice. Never on the default choice; one option at most per role. |

**Deployment choices only.** An option must be a real deployment choice: it changes
what is loaded or how the server runs (drafter, vision on or off, quantization or
projection, context size when it changes memory, the chat-template file, server
flags a request cannot set). Anything a client chooses per API call (thinking or
reasoning on or off, reasoning effort, sampling parameters such as temperature,
chat template kwargs) is not an option; leave the engine's default in
`runtime.arguments` and make sure requests can still override it. The exception is
a server default the engine build does not let a request override: say so in the
option's `help` and cite the creator's report or a measured failed override, so the
choice is the only way to reach the other behaviour.

**The default is the recipe as it runs today.** The recipe's own `runtime.arguments`
and `runtime.environment` hold the upstream defaults, so the default choice
normally adds nothing (`args` and `env` left out); when upstream's default
changes, change the base runtime and the default choice together. Choices carry
only what differs from it.

**Binding.** The chosen choice is merged into the runtime before the platform
compiles it, identically on every rank. An argument or variable with the name
the recipe already sets replaces it in place; a new name is appended. So an
option that needs a different CUDA graph list carries the whole replacement
`compilation-config` argument, and a choice that turns a feature off writes the
variable's off value instead of leaving it out. Two options may not change the
same argument or variable. Options cannot change weights, the image or the
build: different weights are a different Model and recipe, and anything a choice
needs at run time (for example a patch applied at build and switched by an
environment variable) must already be in the image. A choice may not download or
build anything.

**Memory per choice.** When a choice changes what a role uses (a smaller pool for
sharing the Spark, wider weights, a longer context), give it that role's own
`memory` block, sourced like any peak (memory section): the creator's lowest
MemAvailable for that preset (converted against the creator's own reference total less the 2 GiB OS floor),
or the creator's stated total. It stays an estimate: the sweep measures the default launch only and records no
`measured_memory` row when a launch runs a choice with its own `memory` block. It replaces the role's whole block for that choice
(`with_option_choices` merges it into `topology.roles`), so admission, the fleet
profile capacity and every offline memory check judge that choice on it. The
role's own block stays the default launch's, which is what the sweep measures:
measured rows and the published `measured_memory` speak only for launches on the
roles' own memory, never for a choice with its own block.

**Forbidden.** A choice is trusted recipe data with the same limits as
`runtime.arguments` and `runtime.environment`: the platform still owns
security, users, networks, mounts, ports, writable paths, caches and telemetry.
The contract checks the structure (bounds, names, one default, unique names and
values, no conflicting options, every choice merges into a valid runtime) and
the library validation compiles every choice against the platform policy, so a
choice that sets a platform-owned variable such as `HOME` or a cache path, a
reserved `VONK_*` name or a loader-injection variable fails the library check.
Run it as in section 5.

Example (a real option from the GLM 5.3 Flash EXL3 recipe, abridged):

```json
"options": [
  {
    "name": "verification",
    "label": "Draft verification",
    "help": "How many drafted tokens the target verifies per step.",
    "choices": [
      {"value": "standard", "label": "Standard", "default": true,
       "help": "Verify all 7 drafted tokens every step (upstream default)."},
      {"value": "adaptive-k", "label": "Adaptive length",
       "help": "Verify a per-step prefix; needs extra CUDA graph sizes.",
       "args": [{"name": "compilation-config",
                 "value": "{\"cudagraph_capture_sizes\":[1,2,3,4,5,6,8,9,10,12,15,16,20,24,32]}"}],
       "env": {"GLM53_ADAPTIVE_K": "ema"}}
    ]
  }
]
```

Do not offer an option whose extra inputs the recipe cannot declare (for
example a preset that needs downloaded vectors, or one upstream documents as
ineffective): leave it out and say so in the version note.

## 4. Version and explain what changed

`release.version` and `release.released_at` name what the recipe runs. When
the upstream project publishes versions (GitHub releases or tags at the pinned
commit, or a versioned changelog entry), use the upstream version as upstream
spells it, without a leading `v`, and its release date. Otherwise keep the
recipe's own semantic version and bump it with each change. Beside an
upstream that publishes numbers (a version tag, or the version the Dockerfile's
`org.opencontainers.image.version` states) the refresh never steps one, as it would read as
that upstream's next release: the recipe keeps its version until upstream names another. The recipe
document carries no release history; the Git history and the pull request
hold it.

For an update, write a short summary and a few useful highlights in the pull
request: new model capabilities, corrected behavior, engine compatibility,
memory or startup changes, and changes an operator will notice. Separate Model
changes from Recipe/runtime changes. Use release notes where available and
inspect commits between the exact old and new pins. Link each claim to its
supporting release, comparison, commit, or diff. Label performance claims as
upstream claims: display text always attributes a speed figure to its creator
("the creator reports ..."), never presents it as ours, and never ranks or
compares recipes; Vonk Forge does not benchmark them
(`tools/recipes-cli check-display-licences` rejects an unattributed figure). A Recipe's display text also never repeats the recipe's own kit or engine commit (it lives in
`kit-lock.json`, `vendored-upstream.json` or the Dockerfile `ARG`; a copy goes stale when a refresh moves it)
(`tools/recipes-cli check-display-pins` rejects an added Recipe description line with one). Model revisions, operation and evidence ids and image digests stay allowed. Do not infer a speedup or quality gain
from a commit title. Missing or incomplete upstream notes do not prevent a
usable recipe from publishing.

## Refresh selection and repair

Follow newest applicable upstream revisions, not a history of old revisions
under one id. Reuse an exact Model already catalogued; delete an old Model only
when no recipe references it. A distinct weight/runtime variant or topology is
still a distinct recipe. `release` contains only the current version/date;
`tests/recipes/test_recipe_releases.py` rejects embedded history.

Fix a broken creator recipe instead of preserving a broken launch for fidelity.
Keep required specialized implementation, but repair missing imports, invalid
chat weights, output handling or unreproducible build closure with a regression
that fails before the fix. Do not hide defects with non-executable placeholders
(`tests/recipes/test_recipe_executability.py`). A chat validation needs an explicit
runtime chat template, a selected template file, or a served Model declaring
`chat`; a drafter's capability and an embedded tokenizer template alone cannot
make base weights chat-trained (`tests/recipes/test_chat_configuration.py`).

The hourly `.github/workflows/refresh-upstream.yml` and `tools/recipes-cli refresh-upstream`
implement automatic selection (`tests/tools/test_check_upstream_drift.py`,
`tests/refresh_upstream/`): newest release/tag or head, preserving inferred
non-default branches and declared release lines. Never downgrade an ahead pin: a pin
already past the newest release/tag (ahead of it, or diverged and committed later, as
with a release cut from a release branch) follows its branch head instead. A recipe whose
`release.version` is a tag of a named series (`spark-ds41f-1221`) then follows the series tag
with the newest commit, not the head (`pinning.newest_in_series`).
Both scanners read providers through `src/recipe_tooling/upstream_http.py`, which classifies
every failed read once (`Failure`). A rate limit (429, 503, or GitHub's 403 rate limit:
`x-ratelimit-remaining: 0`, `Retry-After`, or a "rate limit" message) is retried with
backoff and jitter, honouring `Retry-After` (seconds or date) or a future `x-ratelimit-reset`; if it
persists it marks that quota pool busy for the advised time (the rest of the run does not
ask it; pools are GitHub REST and GraphQL, the Hugging Face API and its resolver, each with
and without a credential)
and the item is "not checked this run" (`unchecked` in the drift report, unreachable in
refresh), never a review issue or a failed run (a busy provider while reading a kit dependency's newest-release information only turns that information line into "unavailable"). A 5xx or a dropped
connection is retried the same way and, if it persists, is `UpstreamUnavailable`: an error
in the drift report. The refresh and the kit pins catch both as `UpstreamUnanswered`: the
item is unreachable (recipe unchanged, no pull request, an open review issue only updated,
never created or reopened; asked again next run). Any other answer is definitive: a 404
or a refusal (a 403 that is not a rate limit, such as a private repository) is judged as
before, and a kit file that cannot be read for such a reason is a review.
`upstream_http` also counts every provider read made in Python (`LEDGER`: `fetch` and
`open_once` alike): by host, with or without a credential, and by answer (304s, 404s and
"not sent (busy)" included), with the provider quota per pool that the first and the last
answer stated (GitHub's `x-ratelimit-*`, Hugging Face's `RateLimit`). `gh` subprocess calls
are not opens of ours; they show only in the quota delta. The refresh and the drift audit
print it in their step summaries ("Upstream requests"), and annotate the run with a
warning, never a failure, when one of our credentials' quotas ended the run below a
quarter or an authorized open was rate limited. Anonymous origins (per runner IP, shared
with strangers) are listed, never warned about. The pool is shared (the refresh, the drift
audit and validation spend the same `GITHUB_TOKEN` quota), so the warning watches the pool,
not a per-run count.
The refresh keeps one provider cache between runs (`ProviderJson`, saved with the
upstream trees in the refresh cache). A URL that names only full commit SHAs (a commit, a
compare of two commits, a file, README or tree at a commit, a Hugging Face revision or a
page of a Hugging Face commit's history) has
one answer forever: its 200 is kept and never asked again (a 404 is not kept, since a commit
can be published later). Whether a pinned commit, release or asset still exists is asked
every run, never from the kept cache nor from a stored answer earlier in the run: a
force-push and garbage collection can remove it. A GraphQL batch left unanswered keeps
GitHub's entries whole, like any other unanswered read.
Other URLs keep their ETag and are revalidated. Within a run each
URL is asked once: concurrent recipes sharing a repository wait for the first caller's
answer, and a definitive refusal is remembered for the run. Whether an entry is
commit-addressed is decided by its URL, never by the entry's shape. The cache then keeps
what the run used, plus the entries of each origin (host, with or without a credential)
where some read to that same origin got no answer this run (rate limited, unavailable;
any reader's, from the ledger). An unanswered read elsewhere (a codeload or registry
download, a busy Hugging Face read) does not protect `api.github.com` entries: a pruned
entry is asked again next run. A run where a recipe failed keeps everything.
The workflow keeps one cache entry: it lists the cache's parts and sizes in its summary,
and a separate job (the only one whose token may delete caches) deletes the older
`refresh-cache-*` entries of the branch once this run's entry is listed; a failed list or
delete is left to the next run.
What a GitHub repository is now (its latest release, its newest 100 tags, its
default-branch head, archived) is one GraphQL read per 25 repositories
(`recipe_tooling.github_facts`, four batches at once), with the run's token and counted in
GraphQL's own quota (GraphQL refuses anonymous reads: a local run needs `GITHUB_TOKEN`; the refresh
also takes `GH_TOKEN`). The refresh asks it up front for every recipe source, adapter pin and
embedded source (embedded-source heads use the token too); the drift audit for every watched
and embedded GitHub repository, and reads its default-branch, latest-release and creator
README heads from it. A repository GitHub does not know is missing (404); a batch that got
no answer, or that answered a repository only in part (a GraphQL error on its release or
tags), leaves those repositories unanswered this run, never "no release". Named branches, release lines,
branch following, kit files and release assets stay REST reads. The drift audit keeps a
provider cache between runs too (`--cache-dir`), so commit-addressed reads cost nothing twice.
A Hugging Face Model's newest commit comes from the resolver first
(`upstream_clients.huggingface_commit`: an anonymous `HEAD` of
`/{repo}/resolve/main/.gitattributes`, not followed, whose redirect carries
`x-repo-commit`, as does the 404 `EntryNotFound` of a repository without that file; the
resolver's quota is six times the API's, and a busy resolver never stops the API). Each
repository and revision is asked once per run. The model API is read only when the
resolver does not say (gated, private, disabled, missing) or the Model moved, in the
refresh and in the drift audit alike. In the refresh a moved Model's date is read at its
new commit (`models/{repo}/revision/{sha}`) and branch following reads a branch's history
by its head commit (`commits/{sha}`): both are commit-addressed, so a Model that stays
moved (a pin on a non-default branch, a metadata-only `main` commit the refresh leaves
alone) reads only its branch list (`refs`) again on later runs. A kit dependency's newest
revision (information only) comes from the resolver too.
A mechanical move requires compatible vendored/used bytes, retained referenced
launch names, complete selected Model files and passing producer checks. Changes
to patched runtime files or missing selected files need review; metadata-only
changes do not independently justify rebuilding identical content. A Model that is not kit-declared stays at its
revision, without a review, while the creator's kit still names that revision at the commit the refreshed recipe cites (in a
file that can run, not documentation; `Assessor._keeps_checkpoint`). The kit and image move without it, and the pull request
lists the Model as held. Otherwise new weights are a review when an adapter file names a sha256 or a file only the current
revision has, or when the kit left the current revision and does not name the newest one. A kit that names no full revision, or
another one than the recipe's, holds nothing, so a value derived from the checkpoint (a packed size) needs an `hf-revision`
declaration. A file counts as metadata only when both its stored roles and `roles_for` say so
(`model_files.is_metadata`, the one rule for payload comparison and curation). Shared build
contexts refresh together. While every catalogued weights file of a Model that is not kit-declared is still present, a weights file the repository adds is a sibling checkpoint (another quant or encoder) and not part of the Model (`model_files.curate`). A re-shard or rename of the catalogued checkpoint takes the added files; a Model that leaves out weights of its repository takes only the new shards of its own checkpoint, and is a review when its weights went away without them. A kit-declared Model takes added weights for review; `kit-pins lock` moves one that leaves out weights without its siblings. One repository revision may have several Models: a recipe moves to the one with its Model's own files there (`kit_pins.write.successor`), never to the first of that revision; several such Models, or a Model of the expected name with other files, are a review. Human repairs may intentionally diverge with evidence. A Model a vendored creator `recipe.toml` pins (a tessera recipe: `[weights] hf`, `[weights.extra]`, a passed profile's weights, its `[profile.<name>.weights.extra]` drafters adding to the base extras; `recipe_tooling.vendored_kit_recipe`, the one reader the refresh and `test_tessera_serve_wrapper` share) follows the kit: the kit's pin is the newest it may take, so a head the kit does not pin is no drift in the refresh. A person's kit-refresh PR carries the Model to the new pin, enforced by the creator-pin guard (`test_each_recipe_mounts_the_models_its_creator_recipe_pins`), not by the refresher.
What a TensorFold version requires of the launcher (a rank key from 1.3.8, a loopback bind or key from 1.4.5;
`recipe_tooling.tensorfold`) is a review reason of the refresh when a release or a kit's engine commit moves to a version whose
requirement the launcher lacks. A kit image republish says no version, so a multi-node recipe whose launcher passes no rank key is
always a review. The pre-publish `kit-pins check` covers every other release or commit pin.
Residual: a requirement cherry-picked under an older version, and an engine inside a creator's image, bundle or vendored
archive that no lock names, cloned at a build argument's commit, or in a fork not named TensorFold
(`neko-legends/tensorfold-4x-sparks`), are not detected; the hardware sweep is the backstop.
A pinned source-archive digest moves with the pin wherever the Dockerfile states it: an
`*archive-sha256` label or an `ARG *ARCHIVE_SHA256=<digest>` default marks it, and every
occurrence (check line, label reference) moves together.
One rule moves it: when the Dockerfile fetches the pinned archive (`codeload.github.com/<repo>/tar.gz/<commit>`
or `github.com/<repo>/archive/<commit>.tar.gz`), every digest equal to the old archive's digest moves to the new one,
wherever it is written. Announcing it with an `io.vonk.source-archive-sha256` label stays recommended so a reader sees the pin,
but the label is not the only trigger.
An adapter that installs a creator's GitHub release asset pins it by version and
sha256. A refresh moves the `releases/download/<tag>/<asset>` URL and re-pins the
sha256 from the creator's `<asset>.sha256`, checked against GitHub's recorded
digest when GitHub records one. A URL written with `${ARG}` references is read
through the Dockerfile's `ARG NAME=default` lines and left as written; the
`ARG ..VERSION=` and sha256 defaults move instead, and the refresh re-expands the URL
afterwards (it must name the new tag and asset). An adapter that reaches the
repository only through its Dockerfile's `releases/download/` URL (no clone, archive,
codeload, raw URL or commit-named file; the adapter owns the pin and carries no
patches or mods) is judged by the
release: diverged or truncated history and changed source files are not reasons, and
the move is never a no-op. These go to review ("re-pin by hand"): a missing
asset or `.sha256`, a disagreement, a target that is not a release, or a Dockerfile
that does not pin the old asset by sha256. A no-op move (nothing the recipe runs changed) whose adapter
ride-along would add any such reason, or fail to refresh an archive digest label,
keeps its pin without a reason; the next real move raises the review again. So does a no-op move whose vendored
copies differ at the new commit (a README, or a model definition that launches the same): the refresh rewrites no
copy. The refresh never leaves a declared
`source.line`; it only notes that a newer line exists. Moving to another line is a
hand change (engine work) with its own hardware proof.
Before it pushes, the refresh runs what its pull request will run: `tools/recipes-cli check` against main
(`--fail-fast`: the review issue then ends with the failing check's output) and the full suite.
While the latest `publish.yml` run on main did not succeed, a failure there, or of the
checks of the recipe's open refresh pull request, fails the refresher run and names the check instead
of filing an issue against the recipe, because main itself may fail it.
A proven recipe moves too: the refresh rewrites its entry in
`tests/fixtures/proven-recipe-bytes.json` and the sweep re-checks it. A refresh
branch only moves forward (never force-pushed); a PR whose checks failed on an
unchanged refresh is reported in the recipe's review issue and moves forward again
only when upstream or main's checks (`src/`, `tools/`, `tests/`, `.github/`,
`api/recipes/`) change. A run whose main moved `src/`, `tools/`, `contracts/` or `policy/` (the
holds and the upstream watch), or a file of the recipe, since it started defers the recipe to the next run: it prepares no pull request and does not open, reopen or edit the recipe's review issue from the stale result (a recipe sharing a build context counts every member's files). The issue writer checks this at each write. The open pull requests are listed once per run for arming (listed again
only for a PR prepared after that listing). A PR whose checks failed or were cancelled holds no lane: it
does not defer other refresh PRs that share its files; if it merges anyway (a rerun,
or a non-required check failed), a conflicting sibling is regenerated on main.
A mechanical result over the per-run limit refreshes its existing review issue (never opens one)
with that reason, so the issue does not keep an old one.
The vendored-file check the refresher runs at the new commit names that commit in its
messages (`check_adapter(..., at=)`), not the manifest's old pin.
A changed `pyproject.toml` whose diff is only `version = ...` lines is no launch or
configuration change, and nor is an `upstreams.lock.json` that differs only in its
`references` watch list, which nothing builds or launches. An open pull request that
touches a recipe's files defers its refresh, except a draft. A closed refresh pull
request defers its exact target only when an owner or reviewer closed it: the detector
drops the target marker from the body before its own close. A protocol-wheel consumer's Dockerfile and manifest are authored files:
the refresher edits them like any other, and `tools/recipes-cli materialize-protocol-wheel --check` judges
only the wheel filename and the values its labels pin.
Every refresh PR body carries a `## Principles` section that states only what the
move did: pins moved (and any held), proven bytes followed when the fixture changed,
peaks raised when they were, and the sweep re-check only when a recipe document changed.

Respect `policy/base-image-holds.json`: a held base and Dockerfile must agree until the
hold is updated/removed with working evidence; an optional `source` (`<owner>/<repo>`) also
declines that GitHub repository's newer releases, and a newer version of a held image is no review whatever it records (`tools/recipes-cli check-base-image-holds`,
`tests/tools/test_base_image_holds.py`); each hold is a typed contract (`BaseImageHold`), and its
`source` must be a GitHub repository the held recipe follows (its source reference or adapter pin).
`policy/model-revision-holds.json` declines one Model
revision that cannot run on the recipe's Sparks, with its reason; a newer
upstream revision is assessed again (`tools/recipes-cli check-model-revision-holds`,
`tests/tools/test_model_revision_holds.py`). A recipe that mounts every file of its Model follows the files
its Model takes (see curation above); a sibling checkpoint added beside the Model's unchanged files does not
move the recipe (#2749). Recipes in `policy/published-images.json` follow the
published image digest and its recorded build commit, not unrelated newer Git
heads. What makes a recipe follow is its adapter's Dockerfile `FROM` naming that
image repository by digest, not the recipe's own source: a recipe whose source is a creator
or kit repository follows the image just the same, and the commit it follows is the one
the image records about the repository that publishes it (a source or adapter pin of that repository,
else the pinned image's own record, is what the tag is compared with); the kit or creator
repository moves on its own. An image the adapter's kit declares (`kit.dependencies`) stays
with the kit lock, and `policy/base-image-holds.json` keeps a creator's deliberate pin (tonyd2wild's
eugr digest). `tools/recipes-cli check-image-provenance` holds only the claims about the
image's repository (`provenance.source_reference`, the `org.opencontainers.image.revision`
label when `image.source` names it, a `vendored-upstream.json` `source.commit` of it). An image
the policy does not list (an engine's own, such as `ghcr.io/ggml-org/llama.cpp`) is not followed, but
a Dockerfile label whose `image.source` is that engine, not the recipe's own source, must state the
revision the image's OCI labels record of it: read it from the image, never from the tag's release. The refresh corrects such a label in every
recipe it changes. A tag whose image records an older commit than the pin (a promoted release
behind a pin from a newer main image) moves nothing until it passes the pin; prefer
the creator's promoted tag (`latest` moved by a release promotion) over a per-commit
tag such as `main`, so recipes follow releases. A kit that needs a newer engine than the promoted tag
(a pre-release, a commit build) wins: pin what the kit runs. `tools/recipes-cli check-image-provenance --base origin/main` checks changed recipes (a recipe whose published document is unchanged, such as a list rewritten as a `file_selection` rule, is not changed).
An unavailable recorded commit needs the explicit unverified provenance mark
and review; do not claim a byte comparison that could not run. An unreadable
provider (registry, GitHub; `check-image-provenance`, `kit-pins check`,
`check-vendored-upstream`) is a note, skipped this run and re-checked when the recipe next
changes, never a failed check;
missing source is unverified (`tests/tools/test_published_image_follow.py`).
When the refresher moves a published image it also replaces the adapter
Dockerfile's image-description comment (between `LABEL` and the
`# Upstream recipes start it with` line) with one version-free line, only when that
line opens its own comment line; `FROM` and `LABEL` own the identity. A header
without that line is kept and, like kit image pins, keeps the manual header review.
A followed image sets the recipe's `release.version` and `released_at` to the upstream
version (the highest plain version tag) at the build commit the image records, and that tag
commit's date, as section 4 says; for a commit no version tag names, section 4 also says whether the
recipe's own version steps.
A recipe whose image is unchanged keeps its label until something else moves the recipe
(a wrong label alone opens no pull request: it would cost the recipe its proven status); that
move then takes the image's version instead of a step. GitHub not answering is "unreachable", never a fallback;
a followed tag the registry no longer serves is a review.

### Kit-built recipes: the kit declares what it builds on

A recipe built from a creator's kit (a patch stack, launch scripts, a configuration that
names its base engine version, the model it serves, the image it runs on) pins **only the
kit**: `provenance.source_reference` (a `tree` URL, or a `blob` URL of the declaring file).
What the kit builds on is the kit's declaration at that commit, so the recipe never carries
a second, hand-authored pin for it. The patches are written for that exact base; the base
repository's newest release is information, not a candidate (TensorFold v0.6.2 existing
says nothing about a kit whose patches apply to v0.6.0), and neither is a model
repository's newest revision or an image repository's newest tag.

- **Declaration.** The adapter's `vendored-upstream.json` names where the kit declares each
  dependency, as a Renovate-style regex manager: `datasource`, `file` and a `pattern` with a
  named group `version`. Exactly one distinct value must match. The datasources:
  - `git-ref`: a tag, branch or commit of a GitHub repository (`TF_VERSION=...`).
  - `hf-revision`: a revision of a Hugging Face model repository, for the model and for a
    drafter. `binds` names the recipe model (`models[].id`) it pins.
    Declare every full revision the kit's launch files name for a mounted Model. The
    declaration is part of the build context, so a proven recipe gets it with its next
    image change.
  - `oci-image`: a tag (or digest) of a container image repository, locked as the digest of
    its `linux/arm64` manifest.
- **Lock.** `tools/recipes-cli kit-pins lock <recipe>` derives `kit-lock.json` from the kit commit the
  recipe pins: each declared value resolved once to an immutable one (a Git commit, a Hugging
  Face revision, an image digest), recorded with what it named (`"kind"`: `tag`, `branch`,
  `commit` or `digest`). A declared full commit id is recorded as it is, with no provider
  read, so a repository the provider no longer serves cannot block it; tags, branches and
  short ids are resolved. A declared tag or branch the provider answers is gone (HTTP 404,
  410 or 422: a removed nightly image tag, a deleted GitHub tag or branch, a deleted Hugging
  Face branch) keeps the image digest, commit or revision the lock already holds for that
  same repository and ref, locked as `tag` or `branch`: that value is the identity, so
  `lock` and the refresh keep the pin and raise nothing (the refresh notes it as evidence).
  A gone digest or commit is the content itself and still fails, as does a gone ref the
  lock does not hold. `kit-lock.json` is generated output and is never edited by hand.
  Builds read only the lock and never resolve a tag. `lock` also moves what follows it: the
  vendored base archive (mirrored and declared in `adapter-sources.json` with its codeload
  URL as `origin`, never committed; a failed mirror upload names the
  `tools/adapter-sources add` command to rerun) and the Dockerfile's commit, archive file name and digest for a
  `git-ref` base (any other `git-ref` dependency must be named by the Dockerfile or the Dockerfile
  must `COPY kit-lock.json` and read the commit from it, and a Dockerfile whose `image.source` label
  names the kit must likewise name the locked kit commit, or that of a dependency locked in the kit's
  own repository); the recipe's Model binding (and the disk envelope, and removal of the old
  Model once no recipe uses it) for an `hf-revision`, which must be catalogued first with
  `tools/recipes-cli catalog-hf-model`; the Dockerfile's `FROM` digest and `base_image` for an
  `oci-image`. The Dockerfile header comment and licence labels are the author's to review.
- **Declared repository.** A kit that also declares *which* repository (a creator's fork,
  e.g. `ARG TF_REPO=`; a model id; an image name) gives `repo_pattern` (group `repo`),
  or a `repo` group in `pattern` itself when one line pairs the repository with the value
  (a shell `case` on the model id), instead of `repo`. The lock records the repository with
  the value, and a kit that moves to another repository is a review like a moved ref.
- **Branches.** A kit may declare a branch (a creator's fork branch, a Hugging Face `main`)
  instead of a tag or commit. `lock` resolves the head once and locks it as
  `"kind": "branch"`, as a Nix flake locks a branch input; the build and `check` use only the
  locked value, so a moving branch changes nothing by itself. The scanner resolves the head
  again: a moved head is a change of the kit's dependency, so a review.
- **Check.** `tools/recipes-cli kit-pins check` (CI) is the "lock is up to date" gate and enforces, per
  datasource, that the recipe carries no hand-authored pin for a declared dependency: it
  re-reads the declaring file at the pinned kit commit and fails when the committed lock
  differs, when the manifest keeps a hand-authored `source` pin beside a `git-ref`
  declaration, when the Dockerfile and vendored archive do not follow a locked base, when
  the Model bound to an `hf-revision` is not that repository at that revision, or when the
  Dockerfile's `FROM` or `base_image` for an `oci-image` is not the locked digest.
- **Override.** A recipe may deliberately deviate (a known-bad upstream, a mutable alias the
  kit names, a security fix) with `"override": {"ref": ..., "reason": ...}` on the
  dependency (one of `ref`, `commit`, `revision` or `digest`; `repo` only beside one of them). The lock records
  it, refresh reports it as overridden and proposes nothing.
- **Monorepo kits.** A kit that is one directory of a creator's repository, of which the
  recipe uses only the declared values (NVIDIA's playbooks name their TensorRT-LLM image in a
  README), sets `"whole": false` on the `kit` block: only the declarations are checked, and
  the repository's other changes are judged as for any source. The refresh never judges such a
  kit's tier launch files (`recipe.yaml`), so it never moves the kit commit on its own: a kit
  commit that moves while the declarations stay the same is held (the pin stays), and a
  changed declared image or model is a review (see Refresh). A kit whose citation
  (`.../tree/<commit>/<directory>`) names a subdirectory is scoped to it either way: every
  change inside that directory is judged and nothing outside it.
- **Archived kit repository.** Archived is evidence, not a review reason: an archived
  repository stays readable, so the refresh judges it by what changed since the pin, like
  any other kit. Changes that touch nothing the recipe uses (a README pointer) are
  informational and open no issue; changes to used files are reviewed as usual.
  `tools/recipes-cli check-upstream-drift` still lists the archived status as report evidence.
- **Refresh.** The scanner watches the kit and what it declares, never the dependency's own
  channel. A kit move that changes a declared value is a review (the patches were rebased,
  the image is another build; run `tools/recipes-cli kit-pins lock`), except one case (not for a
  `whole: false` kit): a kit that moves a
  declared model to another revision of the same Hugging Face repository whose files, apart
  from metadata, are the catalogued bytes (weights, configuration and tokenizer) moves the
  recipe's Model, its lock and the kit commit together. A different repository, different
  weights, a changed configuration or tokenizer is a review. A declared tag that now names
  another digest of the same image repository moves the recipe mechanically (the lock, the
  Dockerfile's `FROM` and `base_image` digest; the thin layer on top is rebuilt on it), also
  when the kit commit moved with it; another image repository is a review. For a `whole: true`
  kit a changed declared image at a new commit moves mechanically too. A `whole: false` kit
  whose declaration changed (another image or model) is a review, because its launch values
  are not judged and mirroring the image alone would run the old flags on it: the owner
  reviews the tier's launch files, moves `source_reference` to the held kit commit, then runs
  `tools/recipes-cli kit-pins lock` (the lock derives from `source_reference`). A kit move that
  keeps every declared value moves the recipe's source reference, the Dockerfile's kit label
  and the lock together, except for a `whole: false` kit, whose commit is held until its
  declaration changes and is reviewed. Recipes whose kit
  declares nothing machine-readable (or only a floating tag such as `latest`) keep explicit
  pins in the manifest or the Dockerfile and the scanner's newest-upstream rule: there is no
  duplicate to derive.
- **Prebuilt image rule.** If a creator's kit provides a prebuilt image, the recipe runs
  that image, pinned by digest, and does not rebuild it from the kit's sources: the
  adapter's Dockerfile is `FROM <image>@sha256:...` plus, at most, a thin layer (the
  Controller's launcher wrapper, licence texts, the non-root user). Declare the image as an
  `oci-image` dependency, and the image scanning, Trivy and supply-chain path that already
  covers every recipe image covers it. Self-building stays only for kits that publish no
  image. A kit that publishes no image of its own but takes its engine binaries unchanged from
  the engine's published image of the commit it pins (gr8's `ENGINE_SRC=image`) builds nothing:
  the adapter is `FROM` that engine image (an `oci-image` dependency on the kit's declaration)
  plus the kit's runtime files vendored at the kit's paths. `tools/recipes-cli kit-pins check` scans every cited kit at its pinned commit for the container
  images it runs or pulls (Dockerfile `FROM`/`ARG` image defaults, `IMG=`/`IMAGE=`
  assignments, `docker run|pull|create`, compose `image:`; docs, tests and CI files are not
  scanned; engine and base images such as `vllm/vllm-openai`, `lmsysorg/sglang`, `nvcr.io/*`
  are not creator images) and fails when the recipe builds `FROM` none of them. A recipe that
  must not run the kit's image records why in `policy/kit-image-exceptions.json`
  (`{"<recipe id>": "reason"}`); the check names an entry the recipe no longer needs (it runs
  a kit image, or the kit references none) so it is removed. `tools/recipes-cli kit-pins images [<recipe>...]` shows what
  the scan finds.
- **Installed libraries.** An adapter that pip-installs the upstream repository as a library runs
  neither its `examples/` nor its `docker/`, so a change there is no review reason. Recognised:
  `pip install git+https://github.com/<repo>` or its `/archive/` URL, and the vendoring this guide
  prefers: the Dockerfile downloads the repository's archive (`codeload.github.com/<repo>/` or
  `/archive/`), extracts it with `tar -x … -C <dir>` and pip-installs `<dir>` (by path, as `.` after
  `cd <dir>`/`WORKDIR <dir>`, or with extras); `pip install -r <dir>/requirements.txt` installs other
  packages, not this one (`catalog_view.installs_library`). An adapter or recipe that names a path
  under `examples/` or `docker/` runs it from the tree, so those changes stay judged.
- **Judging kit changes.** An adapter built from a whole kit (declared, or one whose files
  cite `github.com/<kit>/tree/<commit>`) is judged by every changed kit file, not only by
  files named by URL. Not runtime: READMEs, changelogs, notices, docs, tests, client-side
  helper scripts such as a new `tools/*.py`, and every path the shared noise rule
  `refresh_model.never_runs` excludes (the rule the kit-moved signal uses too, e.g.
  `experiments/`, `systemd/`, `scripts/port*.sh`, other-hardware tiers). Runtime, so a review: patches, launch
  scripts (`*.sh`, `start`/`serve`/`run` Python), configuration and dependency files,
  Dockerfiles, and any file the adapter ships a copy of, at the same path, at its path below the
  cited directory or under the name the manifest's renames give it (`catalog_view.mirrored_paths`). A diverged
  comparison is never trusted. GitHub's list of changed files stops at 300 and is absent for
  a rewritten history; the refresh then takes every changed file from the two commits' git
  trees (`items.completed`), so a review is about those files and a new head that leaves them
  alone does not reopen it. When a tree cannot be read whole, or holds submodules, the list
  stays incomplete, which is a review.
- **Files an adapter names.** When only the files an adapter uses are judged (no clone, archive or kit;
  a release download included), a changed creator file that our own code in the adapter names by its
  repository path is one of them (`catalog_view.named_changes`), and its change is a review: a job
  script that ports `scripts/draw.py` says so in its docstring. A script at the repository root counts
  by its name, unless the adapter ships a file of that name. Comment lines, documents and copies of
  creator files do not count, so a file that only a Dockerfile comment names is not judged.
- **Scripts and Makefiles an adapter never runs.** An adapter that uses a whole repository that
  is not a kit (an engine it builds or installs) is judged by every changed file too. A changed
  `*.sh`/`*.bash` file that no adapter file (comments included) and not the recipe name, and a
  `Makefile` when no adapter file runs `make`, only decide whether the move is a no-op: when nothing
  else that runs changed (docs beside them), the pin stays (it does not ride along with another
  move) and no issue is opened
  (`catalog_view.unrun_build_files`). A move that does happen judges every changed file, those
  scripts included, so their change is delayed to the next real move, never lost. An adapter that
  names a script it does not carry, or a script glob, runs upstream scripts that may call any
  other, so nothing is waived. An adapter that mirrors a creator script's values (install pins,
  launch flags) names that script in a comment beside them. A used Makefile stays a reason
  whatever its diff (a help line included).
- **A creator whose licence excludes Claude** (`creator_licence.py`: the licence file, at the pin, the
  new commit or the default branch head, names Claude, is empty or is refused with HTTP 403 or 451; or
  `upstream-licences.json` records it as `LicenseRef-MITNC-*`) is followed like any other, but its refresh
  issues and pull requests, and the drift audit's findings about it, hold only our own facts
  (recipe, old and new commit, licence) and carry the label `licence:excludes-claude`: only the
  Gemini agent opens that repository. Every refresh issue and pull request names each creator
  repository's licence at the new commit and says when it changed. A licence never blocks a refresh.
- **Review issues** record the upstream heads (commit and timestamp) they were computed
  from; when a later run sees newer heads the body says "Upstream moved since the last
  check" with the old and new heads. A Model revision that differs from the catalogued
  one only in metadata files (a README edit) is not a move. A review issue closed as not planned
  stays closed while its finding is unchanged: each pin with the content it judged, and the
  reasons it lists without the pins' own commits. That content is the blobs of the changed files
  judged: of a whole repository or a kit's tier subfolder only the blocking ones (the files that
  make the move need review, `classification.blocking_paths`, the same predicate as the reasons)
  plus a patch's target files, and the files an adapter uses or vendors; the head when
  the changed files are not all known; and every file of a Model repository but its metadata. An image digest
  is not in that content: it is part of the held text the finding already covers. A head that
  moves without changing that content keeps it closed; a changed judged file, a moved pin, or a
  new reason or id in one (an image digest, a kit's declared commit) reopens it.
  The kit-moved signal keys on blobs too.

## 5. Validate and exercise the result

HTTP fixtures use the same typed request models in their handlers and tests.
Declare required, optional, nullable and extension fields explicitly, preserve
supported defaults and extensions, and keep deterministic content assertions
separate from structural validation. Raw dictionary equality is not a request
parser. Exercise both streaming and non-streaming behavior when supported.

Use the current [producer validation workflow](../.github/workflows/validate.yml)
for the exact commands and dependencies. Use a writable task-specific cache
for `uv`. Never fall back to older schemas to make a consumer or test pass.

Author representative `validation.serving.checks` in the Recipe and reviewed
qualification definitions in `qualification/recipes/<slug>.json`. The latter has
`id: "<publisher>/<slug>"` and the applicable `recipes` (artifact) and/or
`service_recipes` (HTTP) section; either section may be omitted. It is assembled
with shared fixtures and templates from `qualification/shared.json` by
`recipe_tooling.qualification.definitions_loader.load_definitions`. Duplicate ids fail. Add one
file for a new recipe on one or two Sparks, and none for a larger one (the catalog build refuses both); do not edit a generated plan, authority or catalog count.
Declare aliases matching `ENDPOINT_ALIAS_PATTERN` (lowercase profile identifiers);
`recipe_tooling.qualification.service_aliases` and `tests/qualification/test_qualification_service_aliases.py`
validate them. A colliding active alias receives the sweep's stable suffix;
use the reviewed alias in response assertions.

Service entries choose applicable `smoke_cases` and request templates from the
shared definitions; job entries declare real fixture slots, timeout and output
assertions. Use `src/recipe_tooling/qualification/case_assertions.py` and the typed contract's
assertion variants rather than inventing an ignored assertion. A fixture's
extension, media type and decoded bytes must match the declared slot; include
all referenced fixtures in the package. `tests/qualification/test_qualification_index.py`,
`tests/qualification/test_qualification_case_assertions.py`, `tests/tools/test_optional_inputs.py`
and `tests/recipes/test_media_types.py` enforce closure and slot consistency.
A fixture whose creator data cannot be committed is generated deterministically instead:
`tools/generate-qualification-cube-glb` writes the unit-cube GLB and
`tools/generate-qualification-bvh-rig` the synthetic rig and clips of the AnyTop recipe
(`tests/recipes/test_anytop_adapter.py` keeps the committed bytes equal to the generator's).
A motion or 3D job adapter refuses to publish NaN or infinite output values: a GLB through
`glb_validation.py`, a BVH or its arrays in the adapter itself.
A job input slot for a file type the Controller's extension table does not know (`.bvh`) declares
that one extension and exactly one media type (`text/plain`); the Controller then derives it.

A creator's own smoke proves only what it sends: compare its requests with the
shared cases the recipe selects (A391 turns thinking off per request; MIS_A391
sends only `reasoning_effort` `none`; a Mistral model on vLLM that refuses `none`,
such as Mistral 5 Nano, uses the MIS_LOW_* cases, which send `low` with room for its
reasoning; tessera maps `none` for Mistral 5, so that refusal is vLLM's) and expect uncovered paths to fail first.
A recipe whose engine or launch treats very short prompts apart (`DS41_BOS_GUARD`) lists `HI`.

A media smoke proves one small, safe output, not full-quality generation. Keep
native resolution, topology and output codecs; use the smallest frame count the
model accepts and a few denoising steps (retain required distilled schedules).
Declare per-job controls as Recipe knobs bound to runtime arguments, then select
small values in the qualification `parameters`. Cross-field rules a scalar
cannot state (a canvas area, a control type that must match its file) stay in the
adapter and refuse before any model work; ranges stay in the knob (see Job options).
A job knob may also carry `minimum`, `maximum`, an integer `step` (grid
`minimum + k*step`) or `allowed_values` (an enum; no range with it); the default's JSON
type is the knob type. Its `label`, `description` and `unit` go in the recipe's display
(`knobs.<name>`), so rewording never changes the digest. Each job knob must be bound by
exactly one runtime argument and keep `change_effect: none`; the library check refuses
others, and a display naming an unknown knob.
Do not add undeclared parameters: the Controller refuses them. Qualification
JSON is outside `document_sha256(recipe)`, although fixture/package bytes and
image source identities can change. Adding knobs changes the Recipe document;
preserve hardware-proven documents and their complete image build contexts.
Review every consumer of a shared context against hardware passes before editing
it. LTX BF16 distilled and TRELLIS retain their existing smoke settings because
their contexts are shared with proven LTX FP8 and Pixal3D respectively; do not
fork these adapters to introduce smaller smokes.
An explicitly requested source change, such as a reviewed protocol-wheel
refresh, updates the reviewed source pin without creating hardware evidence.
Keep prior passes and unknown image provenance unchanged; reviewed source bytes
do not certify the new runtime image. `tests/qualification/test_qualification_case_assertions.py`
guards every reviewed shared context and verifies that historical passes do not
become public proof of the refreshed context.

For pipelines that select native buckets, metadata assertions declare
`native_dimensions` (kind, target size and T2V aspect ratio) instead of fixed
width/height. The shared loader uses a stdlib translation of the pinned upstream
bucket rule and reads the digest-checked PNG fixture's IHDR dimensions for I2V.
Only resolved width/height
reach consumers. `tests/recipes/test_native_dimension_expectations.py` guards the
source pins, automatic-sizing contexts and wrong-dimension rejection.

A job adapter reads the platform's `VONK_JOB_TIMEOUT_SECONDS`, shares one
monotonic deadline and kills its process group on expiry with stderr evidence
(`adapters/video/mova-pytorch/run.py`).

### What the sweep checks

The sweep process and verdict meanings live in
[AGENTS.md](../AGENTS.md#hardware-sweep-operation). Author for its actual executors:

- **HTTP service:** for chat, stream once to measure TTFT and tokens/second
  (shaped by the route's reasoning facts like the fallback serving checks; with
  no published facts the request is sent as written); an empty stream fails the
  smoke (engine error, spent token budget or no tokens) and no cases run;
  otherwise run the reviewed cases; without reviewed service cases, use the Recipe's serving
  checks. Functional `assertions` gate execution (response shape, alias, choice,
  parsers, bounded content). `quality_assertions` record expected-answer misses
  as notes without failing a runnable recipe or filing a defect. An HTTP error
  answer to a POST case (not a wait, not a key refusal) once the engine has
  passed an earlier POST of the run, which still passes when asked again, is the
  recipe's failure; otherwise the error stays the platform's (`smoke-request`).
  Declare only the requests the engine serves. Generic chat
  cases switch thinking off per request, while markup rules still apply. Keep
  the two assertion classes separate (`tests/sweep/test_sweep_smoke.py`,
  `tests/qualification/test_qualification_chat_cases.py`, `tests/sweep/test_sweep_vonkctl_smoke.py`).
  When the launch's facts say `structured_output: true`, a passed smoke ends with
  one `json_schema` request (`structured-output`); a final HTTP error or a reply
  outside the schema is never a failure: it publishes the quality note "Route did
  not honour response_format" and `file-issues` opens one `hardware-test` issue per
  recipe identity, because the capability fact needs fixing; it closes when the
  recipe's content moves on or the probe passes. A wait, no answer, or
  an error after which the engine no longer serves the declared case records
  nothing (`smoke.structured_output_probe`, `issues.file_issues`).
- **Quick probe (serving recipes, after the pass):** outside an owner window, a passed
  serving lane is held `probing` for about three minutes (`spark_sweep/quick_probe`,
  `spark_sweep/sweep_probe.py`). The lanes follow the launch's published API facts
  only: warm decode (code and prose, 512 tokens, temperature 0, after one unscored
  warm-up), 8K and 32K prefill with an immediate replay and a needle in the 32K
  prompt (each only when it fits the served window), a staggered burst of up to four
  (never above the declared concurrency), a tool call when tools are declared, an
  image question for image input, and embeddings, speech or transcription for those
  modes. It never fails, requeues or re-qualifies a recipe: a lane that does not
  answer is "not measured" with a closed gap code. The result is the public
  `QuickProbeResult` (keyed content, suite and option choice set), stored as evidence
  and published in the catalog entry's `quick_probe`: the all-defaults figures as
  `standard`, other measured choice sets as `variants` labelled by their non-default
  choices. Nothing to author: declare the API facts truthfully.
- **Artifact job:** create/upload/submit one job against the
  held run, follow its receipt, download outputs and evaluate output count,
  names, media/format, size, image/audio/video metadata, GLB structure, ZIP entries
  or declared document/transcript assertions. `spark_sweep/smoke_job.py` and
  `spark_sweep/job_assertions.py` are the executors. Host-unobservable assertions
  are recorded as `not_evaluated` with a reason, never silently passed. Video
  inspection needs ffprobe; inspect any missing observation before claiming
  coverage (`tests/sweep/test_sweep_jobs.py`,
  `tests/recipes/test_image_output_contracts.py`).
- **Other non-OpenAI services:** `readiness-only` proves health/routing only;
  never call it successful generation (`spark_sweep/smoke.py`).

The sweep records telemetry as total minus available memory per node, including
the OS. A run observed alone above its declared bytes plus
`spark_sweep.memory.OS_ALLOWANCE_BYTES` gets a quality note, not a failure
(`tests/sweep/test_sweep_smoke.py`). These observations and upstream performance
are not measurements of every topology/configuration. Test the selected runtime,
not merely a Model capability. Full qualification also needs restart/cache reuse
and relevant fault recovery; structural checks and hosted builds cannot prove
CUDA inference or fabric behaviour (`tests/qualification/test_family_aware_coverage.py`,
`tests/qualification/test_qualification_authority_contract.py`).

### Catalog guard repair map

`tools/recipes-cli check` runs every check of validate.yml's check phase in one process
(`--cached` judges the staged change, as the pre-commit hook does; names restrict the run);
each `check-*` command also runs alone with its own arguments
([tooling entry points](../AGENTS.md#tooling-entry-points)).
Run the full suite; the named guards below are not a substitute for it. Each
failure should identify the recipe/input and be repaired at its source, never
by deleting coverage or weakening an assertion. Source-backed version notes,
newest-applicable selection, fix-over-fidelity and truthful evidence are author
review policies; no static guard can prove upstream completeness or honesty.

| Guard/test | Required invariant and repair |
| --- | --- |
| `tests/tools/test_contracts.py`, `tests/tools/test_contract_examples.py` | Strict root/field/relationship validation, bounded paths/argv, source/file identities. Correct data to the current definitions; regenerate examples/schemas after a contract change. |
| `tools/recipes-cli check-recipe-model-references`, `tests/recipes/test_recipe_model_references.py`, `tests/tools/test_display_split.py` | Every pinned Model/file exists at the exact digest, and every Recipe and Model has exactly one display file and none is orphaned. Catalog the missing immutable Model or update all bindings together; add or remove the display with its document. |
| `tools/recipes-cli check-changed-recipes` (local runs), `tests/tools/test_check_changed_recipes.py` | The recipes a change touches pass the catalog build and the dev platform's own validator, as CI requires of the whole library. The message is that code's: correct the recipe, its Dockerfile or its qualification file; an engine or topology the platform lacks lands in vonk-forge first. |
| `tools/recipes-cli compact-recipe-files --check`, `tests/tools/test_recipe_source.py` | A Model file list that a `file_selection` rule reproduces exactly is authored as the rule; expansion is the published document. Run `tools/recipes-cli compact-recipe-files`. |
| `tools/recipes-cli check-model-families`, `tests/tools/test_check_model_families.py` | One consistent catalog hierarchy in the displays. Add the Family/Line/Model to `display/families` or correct the Model display's `lineage`; never a format in a Family or Line. |
| `tools/recipes-cli check-display-about`, `tests/tools/test_check_display_about.py` | An added or changed recipe whose `runtime.engine` has no `display/engines/<engine>.json`, whose source account no `display/creators/*.json` claims in `owners`, a source account two creators claim, or an added or changed Family without `about`. Write the missing explanation from primary sources (see the Model section on explaining choices); add the account to the existing creator when it is the same person or organisation. |
| `tools/recipes-cli check-recipe-topology --base origin/main`, `tests/recipes/test_recipe_topology_check.py` | Existing id keeps Spark count. Create a distinct topology id. |
| `tools/recipes-cli check-concurrency-binding --base origin/main`, `tests/recipes/test_concurrency_binding.py` | A change never leaves a recipe's concurrency argument (`--max-num-seqs`, `--max-running-requests`, `--parallel`, ...; `api_checks.CONCURRENCY_ARGUMENTS`) newly unbound: an added recipe, and each launch variant (base and every option choice) of a modified or renamed one where it was bound or absent at the base, binds it to the `concurrency` setting, which carries the creator's value. Like the context window, a choice may replace the bound argument with its own integer. An unchanged literal is not judged. Bind it. |
| validate.yml "Contract change class", `tests/tools/test_contract_version.py` | `_version.py` holds `CONTRACT_MAJOR` and the placeholder `"<CONTRACT_MAJOR>.0.0"` (never a hand-set version), and a breaking change raises `CONTRACT_MAJOR` by one. Restore the placeholder, make a new field optional, or raise the major for an intended break. |
| `tests/tools/test_catalog_reader.py` | The consumer reader keeps every readable entry: an unknown word stays as an `UnrecognisedWord`, an unreadable optional block is dropped while its entry stays, an entry with malformed execution data is skipped, and only a wrong envelope or major or a digest mismatch refuses the index. Keep producer validation strict; change the reader's rules in `catalog_reader.py` only. |
| `tests/recipes/test_recipe_executability.py` | Unique normalized titles, executable metadata/entrypoint, actual shebang/ELF for copied executables. A multi-node recipe that sets `NCCL_NET=IB` (no socket fallback) on an `nvidia/cuda` adapter must install `ibverbs-providers` in the Dockerfile's final stage. Repair the launcher, display or image packages; do not publish placeholder tags. |
| `tests/recipes/test_creator_intake_launchers.py` | A Python launcher starts the engine by exec, or only under `if __name__ == "__main__"`; never at module level, because spawned workers re-run the launcher's main file (SGLang and vLLM spawn engine children; a module-level launch starts the server again inside the child, which dies while bootstrapping). The guard fails one of our adapter files (`tests/own_adapter_files.py`: creator copies are not judged) that calls `runpy.run_module`/`run_path` at module level; in-process launchers under a `__main__` guard stay valid. |
| `tests/recipes/test_ray_poll_interpreter.py` | A launcher that starts a Ray head polls the cluster with `sys.executable`: the image's `python3`, the interpreter a build-time `import ray` check runs under. Never name an interpreter path the image may lack. |
| `tests/recipes/test_recipe_model_mounts.py`, `tests/recipes/test_adapter_model_mounts.py` | Model mounts and adapter paths agree and all ranks receive files. Repair targets/roles and local loader paths. |
| `tools/recipes-cli check-build-context-sources`, `tests/tools/test_check_build_context_sources.py` | Every COPY source is shipped. Add the actual local file or fix the context-relative reference. |
| `tests/recipes/test_recipe_build_inputs.py`, `tests/tools/test_build_network_hosts.py` | All external build stages are immutable and declared once; URL hosts are allowed. Pin every external base and declare real egress. |
| `tools/recipes-cli check-vendored-upstream`, `tests/tools/test_check_vendored_upstream.py` | Declared vendored files match immutable upstream bytes. Re-vendor them; carry intentional changes as explicit patches/overlays. An adapter that also vendors a directory of a second upstream lists it under `also` (`repo`, `commit`, `files` prefixes). The manifest is the typed contract `recipe_tooling.vendored_manifest.VendoredManifest`: an unknown key or wrong type is a problem, not silently ignored. |
| `tools/recipes-cli check-upstream-licences --base origin/main`, `tests/tools/test_check_upstream_licences.py` | Every upstream an adapter vendors files from (`check-vendored-upstream`'s own classification, `vendored_upstream.upstream_files`) has an entry in the root `upstream-licences.json`: its SPDX licence and licence-text paths (under `licenses/<owner>/<repo>/`, or a licence file the adapter already vendors), or `unlicensed-upstream` with the issue asking the creator for a licence. The file and `licenses/` sit outside every build context, so they never change a recipe's identity or image key; licences are informative and never gate a recipe. A missing entry fails only for an adapter directory the change adds; for an existing adapter (a refresh that moves its upstream) it is a note, so a refresh is never blocked. A named licence text that is missing follows the same rule, so removing an adapter that held a shared upstream's text is a note. |
| `tools/recipes-cli check-model-construction-device`, `tests/tools/test_check_model_construction_device.py` | New adapter runtime code (added lines, code only; vendored archives and verbatim creator copies excluded, by the same `recipe_tooling.verbatim_copies` rule as `check-pickle-loads`) builds no full model as real CPU tensors (`init_weights_on_device(cpu)`, `low_cpu_mem_usage=False`) and puts no CUDA device in a model constructor. Build on meta, assign the checkpoint, fail on any parameter left on meta, then let the loader place the model. Upstream source a patch script rewrites is text to this guard: prove it with the adapter's patched-source behaviour test. |
| `tools/recipes-cli kit-pins check`, `tests/tools/test_kit_pins.py`, `tests/tools/test_kit_prebuilt_images.py` | Kit declarations, lock, image/base/model consumers agree. Regenerate the lock; use a justified override/image exception only for an intentional deviation. |
| `tools/recipes-cli check-image-provenance`, `tests/tools/test_published_image_follow.py` | Claimed build commit matches the selected source image. Fix provenance or supply the supported explicit unavailable-commit evidence. |
| `tools/recipes-cli check-base-image-holds`, `tests/tools/test_base_image_holds.py` | A held digest stays consistent and a hold's `source` is followed by the recipe. Change/remove the hold only with replacement evidence. |
| `tools/recipes-cli check-model-revision-holds`, `tests/tools/test_model_revision_holds.py` | No recipe uses the Model revision its hold declines. Remove the hold only with evidence that the declined revision runs. |
| `tests/qualification/test_memory_envelope.py`, `tests/qualification/test_single_spark_memory_headroom.py` | Memory consistency, component accounting and need checks. Repair the reported launch/envelope inconsistency; follow the memory section above. |
| `tests/qualification/test_recipe_capabilities.py`, `tests/recipes/test_chat_configuration.py`, `tests/recipes/test_served_model_name.py` | Served Model, parser flags, aliases (a vLLM `--lora-modules` name is a served name), tags and cases agree. A launch that declares tool flags in its runtime arguments is judged by them alone; a vendored start script counts only when the arguments declare none. Enable the real launch support or stop claiming the capability; use chat-trained weights or an explicit supported template. |
| `tests/recipes/test_recipe_option_controls.py`, `tests/recipes/test_recipe_contracts.py` | Deployment choices and base defaults execute as declared. Bind actual runtime differences, keep request controls per request. |
| `tests/recipes/test_recipe_releases.py`, `tests/recipes/test_recipe_refresh_repairs.py` | Current release metadata, valid dates/version shape and bounded source closure. Correct release data or repair the specific refresh regression. |
| `tools/recipes-cli check-job-scratch`, `tests/recipes/test_job_writable_paths.py`, `tests/recipes/test_adapter_output_staging.py`, `tests/recipes/test_local_media_path_exists.py` | Managed writable paths, atomic outputs, existing local media inputs. Fix path handling; do not add root/broad-write workarounds. |
| `tests/recipes/test_job_runtime_toolchain.py`, `tests/recipes/test_cuda_extension_builds.py`, `tests/recipes/test_torchaudio_torchcodec.py` | Required compilers, ABI-compatible media/native dependencies and build flags exist. Fix the locked image environment and import/build smoke. |
| `tools/prepare-remote-code-smoke`, `tests/recipes/test_remote_code_build_smoke.py` | Pinned selected remote Python modules that the recipe's engine imports pass check_imports in the installed image. Add hash-locked dependencies and build-time native import checks, not runtime installation. |
| `tests/recipes/test_recipe_packages.py`, `tests/recipes/test_recipe_package_closure.py`, `tests/recipes/test_exact_model_file_closure.py`, `tests/recipes/test_explicit_hf_file_manifest_closure.py` | Self-contained source/fixture/Model closure, no weights/OCI payloads; deterministic bytes are the `catalog` job's double build in validate.yml. Include required local inputs and recalculate generated manifests through the builder. |
| `tests/qualification/test_qualification_definitions_loader.py`, `tests/qualification/test_qualification_index.py`, `tests/qualification/test_qualification_case_assertions.py`, `tests/qualification/test_qualification_service_aliases.py` | Every recipe is defined/scheduled; ids, aliases, fixtures and assertions resolve. Repair the per-recipe source definition, not generated outputs. |
| `tests/qualification/test_family_aware_coverage.py`, `tests/qualification/test_qualification_coverage_identity.py` | Coverage equivalence binds actual runtime/topology/content identities. Rebuild coverage and fix false equivalence. |
| `tests/recipes/test_prebuilt_images.py`, `tests/tools/test_publish_image_guard.py`, `tests/tools/test_release_bundle.py`, `tests/tools/test_release_assets.py` | Plan/source/build keys, digests, signed index and packaged bytes agree. Rebuild/resolve the correct artifacts before signing. |
| `tests/sweep/test_sweep_guards.py::test_progress_clocks_are_written_only_by_the_verdict` | Any `spark_sweep/` file (and `tools/sweep-recipes`) other than `verdict.py` (and `adopt_in_flight`'s clock-gap shift in `sweep_platform.py`) that writes a watch's `progressed_at` or `wait_started_at`. A held Controller receipt suspends only the engine window: its wait ends once the forward marks have not risen for `SweepConfig.held_stall_seconds` (1800 s; a wait-free poll never restarts it; an engine start is left to the Controller's own stall alarm), through `_expire_wait`, with a status alert naming the lineage and a `ControllerWaitHold` that keeps the recipe out until its identity or the Controller release changes or the wait resumes. Whole-tree like the other sweep guards, so it also fails an old writer. |
| `tools/recipes-cli check-test-git`, `tests/tools/test_check_test_git.py` | An added test line runs git (an argv headed `git`, a `git`-named helper, `git ...` in a shell string, a `GIT_*` env key). Tests never use git: the tool under test takes its changed set, commit or epoch as an argument and the CI step or hook supplies it from git; feed it diff text (`tests/added_diff.py`). Only added lines are checked and there is no allowlist. |
| `tools/recipes-cli check-trap-kill-variable`, `tests/tools/test_check_trap_kill_variable.py` | An added line under `tests/**/*.py`, or in an adapter shell launcher (`adapters/**`, a file without an extension or `*.sh`), with a `trap` whose action kills one `"$var"` (`trap '... kill "$nap" ...' TERM`, also `kill -TERM -- "$x"` and `kill -s TERM "$x"`). A TERM landing between `cmd &` and `var=$!` makes `kill ""` fail and orphans the child, which holds the captured pipes or leaves a bare `wait` hanging (the Basalt launcher flake, 2026-12-14). Use `kill $(jobs -p)` plus a bare `wait`, or `exec` the command. Only added lines are checked and there is no allowlist; verbatim creator copies are skipped (a refresh cannot edit them), and a proven launcher keeps its old line (proven recipes are not changed pre-emptively) until its content changes. |
| Ruff `TID251` (`[tool.ruff.lint.flake8-tidy-imports.banned-api]` in `pyproject.toml`) | `urllib.request.urlopen`, `build_opener` or `HTTPRedirectHandler` anywhere outside `src/recipe_tooling/upstream_http.py`, in any file, not only added lines. `upstream_http` drops `Authorization` when a redirect leaves the original scheme and host (Docker Hub's presigned blob URLs answer 400 to a Bearer header), so a new redirect policy belongs there. Open provider URLs through `fetch` there (bounded retry, `Retry-After`, per-host busy memory); a persistent 429/503 is `UpstreamBusy`, "not checked this run", never an issue. A caller that must not retry goes through `open_once` in the same module: `src/recipe_tooling/refresh_auth.py` (the App credential exchange: POST, a GET of `/installation` and a DELETE; a security edge, never retried), `src/recipe_tooling/adapter_sources.py` (its own jittered retry with mirror fallback), a local fixture server in a test. `spark_sweep/smoke.py` keeps its own `urlopen` with a reasoned `noqa: TID251`: it opens the served recipe's own endpoint, not a provider, and the sweep layer may not import `recipe_tooling.upstream_http` (`tests/tools/test_package_import_direction.py`). `tools/prepare-remote-code-smoke` runs inside the image and holds the opener only as script text. |
| `tools/recipes-cli check-pickle-loads`, `tests/tools/test_check_pickle_loads.py` | An added Python line that calls `torch.load` without `weights_only=True`, or `pickle.load`/`loads`/`Unpickler` (`_pickle`, `cPickle` too). Unpickling runs code the file names; a weights-only load reads tensors only. Prefer safetensors for new files. A file is skipped as a verbatim creator copy (so a refresh is never blocked) only when it is under an `also` prefix, or when it is not ours (`ours`, the Dockerfile, the manifest, `kit-lock.json`) and the adapter pins an upstream: a `source` without `unverified`, a locked kit base, or GitHub source and 40-hex revision Dockerfile labels (`recipe_tooling.verbatim_copies`, the pin `check-vendored-upstream` compares against). Every other file is judged. Only added lines count. |
| `tools/recipes-cli check-recipe-source-reference`, `tests/tools/test_check_recipe_source_reference.py` | A changed recipe whose `provenance.source_reference` the upstream drift watcher cannot pin to a commit (`upstream_drift.inventory.recipe_source_pin`, the one owner of the rule, shared with the watcher). Link the repository at its commit: `huggingface.co/<owner>/<repo>/tree/<sha>` (or `resolve/<sha>`), `github.com/<owner>/<repo>/tree/<sha>` (or `commit/<sha>`); a Hugging Face `/blob/<sha>/README.md` link or a docs page (unsloth.ai) is refused. A recipe without a reference is not watched. Only changed recipes count. |
| `tools/recipes-cli check-model-revision-env`, `tests/tools/test_check_model_revision_env.py` | A new recipe, or a change of an environment variable named `*_REVISION` or of the selected Models, that leaves such a value other than the `source.revision` of a selected Model. `refresh-upstream` moves an environment value equal to a moved Model's old revision. A recipe unchanged in both is not judged: correcting it moves a proven recipe's digest. |
| `tools/recipes-cli check-nccl-ib-hca`, `tests/tools/test_check_nccl_ib_hca.py` | An added line under `adapters/` (scripts and extensionless launchers too, not `.md`/`.rst`/`.txt`) that assigns `NCCL_IB_HCA` to anything but the inherited platform value (`$NCCL_IB_HCA`, `environ["NCCL_IB_HCA"]`, optionally with a `${NCCL_IB_HCA:-...}` default). Each 200 Gb/s port is two RDMA devices and the helper names both; one device cuts the link to about 112 Gb/s. Read or forward the variable, never set it. A verbatim creator copy (`recipe_tooling.verbatim_copies`, as for `check-pickle-loads`) keeps the creator's own value and is not judged (owner, 2026-12-13). Only added lines count. |
| `tools/recipes-cli check-nccl-selector-copy`, `tests/tools/test_check_nccl_selector_copy.py` | An added line under `adapters/` (not `.md`/`.rst`/`.txt`) that hands the inherited `NCCL_SOCKET_IFNAME` or `NCCL_IB_HCA` unchanged to another environment variable (`environ[x] =`, `env[x] =`, `setdefault`, a `"NAME":` entry, an upper-case `NAME=`, or any name after `export`/`-e`/`--env`, also as its `${NAME:-...}` default) or to a `--option` on the same line. The helper exports them with NCCL's exact-match `=` (`==<netdev>`, `==<dev>:<port>[,...]`; `TP_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` are bare), which UCX, Open MPI, `MN_IF_NAME`, sockets and RDMA libraries read as a name that does not exist: strip it first (`${NCCL_IB_HCA#=}`, `.lstrip("=")`). Forwarding the same name and lower-case locals (read, then strip) pass. A verbatim creator copy is not judged. Only added lines count. |
| `tools/recipes-cli check-ngc-shell-entrypoint`, `tests/tools/test_check_ngc_shell_entrypoint.py` | An adapter launcher installed as `runtime.entrypoint[0]` on an NGC image (`nvcr.io/nvidia/{vllm,pytorch,tensorrt-llm}`, including `tensorrt-llm/release`) that does not start with `#!/bin/sh` or `#!/bin/bash`. The image sets `BASH_ENV=/etc/bash.bashrc`, which sources `/etc/shinit_v2` and selects the image's CUDA compat driver; a non-shell launcher (Python `execv`, `#!/usr/bin/env python3`) skips it and runs on the host driver (`cudaErrorUnsupportedPtxVersion`). An NGC-image entrypoint must be a shell script. Judged when the diff adds or changes the launcher or its Dockerfile (a base-image switch counts). |
| `tools/recipes-cli check-media-url-cap`, `tests/tools/test_check_media_url_cap.py`, `tests/recipes/test_media_url_cap_steps.py` | An adapter Dockerfile the diff adds or changes, built by a `vllm` or `tensorrt-llm` recipe, does not run that engine's cap step (`cap-vllm-media.py`, `cap-trtllm-media.py`) in a final-stage `RUN`, or its build context lacks a byte-identical copy of the one `adapters/_shared/<hash>-<step>` version; or `adapters/_shared/` holds other than one version of a step (a corrected step replaces the old file, and the refresh then replaces each stale copy). The refresh adds both (and lists the copy under `ours`) to the Dockerfiles it edits; by hand: [Media downloads](#media-downloads). Only added or changed Dockerfiles count; there is no allowlist. |
| `tools/recipes-cli check-source-build`, `tests/tools/test_check_source_build.py` | An added line in a Dockerfile a recipe builds fetches rustup-init by version from `rustup/archive` with its published sha256; an added or changed one that compiles against CUDA runs the sm_121 scan on the result. Add the step; a Dockerfile no change touches is not judged. |
| `tools/recipes-cli check-wire-only`, `tests/tools/test_check_wire_only.py` | An added line under `contracts/src/` defines a public top-level function not named in `SHARED_FUNCTIONS` (`vonk_forge_contracts/__init__.py`, the one owner list), or walks the filesystem (`glob(`, `rglob(`, `.iterdir(`, `os.walk(`, `open(`, `.read_text(`, `.read_bytes(`, a `library_root` or `root: Path` parameter). The wheel is wire only; a check over the library or a status derivation lives in `src/recipe_tooling` (`library_checks`, `qualification/status`, `qualification/api_checks`). Name a new shared function in the list, or move the code out. Only added lines count. |
| `tools/recipes-cli check-closed-sets`, `tests/tools/test_check_closed_sets.py` | A closed set is defined outside `contracts/src/vonk_forge_contracts/executed.py` or `shown.py` (a `StrEnum`/`Enum`, a module alias of a multi-value `Literal`, or an inline multi-value `Literal` on a field), or a field uses a `shown.py` set without `Annotated[X \| UnrecognisedWord, KeepUnrecognised]`. Move the set into the module that matches (`executed.py` when the platform executes it, `shown.py` when a reader keeps unknown words of it); a strict producer twin of a `Published<Name>` class keeps the bare set. Single-value tags stay inline. |
| `tools/recipes-cli check-final-stage-ldd`, `tests/tools/test_check_final_stage_ldd.py` | An added or final-stage-changed adapter Dockerfile on a plain CUDA runtime/base image copies a binary into `bin/` without `RUN ! ldd <binary> \| grep "not found"`. Only added lines count. |
| `tools/recipes-cli check-dockerfile-paths`, `tests/tools/test_check_dockerfile_paths.py` | An added line in `src/recipe_tooling/**/*.py` joins a path with the literal `"Dockerfile"` (`directory / "Dockerfile"`). An adapter may build from named Dockerfiles (`execution.build.dockerfile`, e.g. `Dockerfile.fp8-dflash2-c8`) and hold several; take them from `recipe_tooling.build_context.adapter_dockerfiles` or the recipe's declared `dockerfile`. Docstrings and comments are not code. Only added lines count. |
| `tools/recipes-cli check-identity-compare`, `tests/tools/test_check_identity_compare.py` | An added line in `src/`, `spark_sweep/` or a `tools/` Python script that compares (`==`/`!=`) an operand ending in `.identity`, `.runtime_image` or `.build_key`, a read of one of those keys (`row["build_key"]`, `pin.get("build_key")`) or a call of an `*_identity(...)` function (`current_identity`, `content_identity`); serialises an identity (`.identity.model_dump_json(`); or uses `.identity` as a dict key. A recipe image is its digest: compare through `recipe_tooling.qualification.identity` (`same_execution`, `execution_key`, `image_digest`), the one owner (out of scope by path). Only added lines count. |
| `tools/recipes-cli check-display-licences`, `tests/tools/test_check_display_licences.py` | An added `"spdx"` line in `display/models/*.json` that is not an SPDX licence list id or expression in its canonical spelling (`MIT`, `Apache-2.0`, `A AND B`), `LicenseRef-<Name>` with `[A-Za-z0-9.-]` only, or `NOASSERTION`. Write a licence the list lacks as `LicenseRef-<Name>`, one spelling per licence, and keep its url. The list is the one `packaging.licenses` ships (pinned in `uv.lock`): an id newer than that list is a `LicenseRef-` or a `packaging` bump. It checks the id's shape only; a licence never gates a download or run. It also rejects a sentence in added `display/**/*.json` text with a speed figure (tok/s, tokens per second, it/s, TTFT in ms, "Nx faster") that names no creator or upstream (a rate is the creator's claim, never ours), and a Hugging Face `license.url` at the Model's own repository and revision that names neither `README.md` nor a file of the Model document. Only added lines count. |
| `src/recipe_tooling/added_lines.py`, `tests/tools/test_added_lines.py` | The one parser of the diff the added-line guards read (the `check-*` guards above, `check-model-construction-device`, `check-writable-state-env`). A block the same diff deletes unchanged (a verbatim move or split; one uniform indentation shift allowed; Python launchers and `.py` count as one file type) is not an addition, so moving code does not re-surface old findings. Each guard passes its own `judged` predicate, and a deletion pays only when it judges both the file the block left and the file it entered: a block leaving an exempt owner or an out-of-scope file is still new work where it lands. A deleted block pays for one copy only; an edited or copied line stays added. A guard whose verdict depends on context (`check-serial-reads` reads the loop line, `check-estimate-gates` the test function) judges again when that context gained a line. |
| `tests/tools/test_guard_paths_exist.py` | Every repository path a guard names matches at least one path in the tree: slash literals, `ROOT / "a" / "b"` chains and bare top-level names (`RECIPES = "recipes"`) in the check modules (`src/recipe_tooling/checks/`) and `src/recipe_tooling/added_lines.py`; the same kinds of scope in four test-side scans (`test_admissible_memory_declarations`, `test_admission_maximum_cap`, `test_own_pulls`, `test_qualification_evidence_publisher`); both `single-source-values.json` files; and each `LAYERS` directory must also own a file the import-direction walker reads (`.py` or a shebang launcher). It catches a scope whose directory disappeared. It does NOT protect a prefix scope on a directory that survives the move (`tools/` after code leaves it still exists): a review of a move must re-point those by hand. The first segment is a listed name or a current top-level directory, so a new directory such as `src/` is covered. Write scopes as plain literals or `/` chains. No allowlist. |
| `tools/recipes-cli check-document-reads`, `src/recipe_tooling/added_lines.py`, `tests/tools/test_check_document_reads.py` | An added line reads a Recipe, Model or display JSON by hand (`json.loads` then `doc["runtime"]`). Read it through `vonk_forge_contracts` (`read_recipe`, `read_model`, `read_recipe_display`, `read_model_display`, `read_recipe_api`) or `src/recipe_tooling/qualification/documents.py` (`src/recipe_tooling/qualification/recipe_source.py` owns the authored `recipes/<slug>.json` read and its expansion); only added lines are checked. A bare `recipes`/`models`/`display` key of a loaded value (`catalog["recipes"]`, `catalog.get("recipes")`) names no document; a path-valued key (`files["recipes/a.json"]`) does, and a name being assigned is not a read of it. |
| `tools/recipes-cli check-recipe-api`, `tests/recipes/test_api_contract.py` | An OpenAI-interface recipe (every recipe, on pull requests and nightly) has no `api/recipes/<slug>.json`, or its facts contradict the runtime (parser, vision, context binding, tool choices, effort levels; on llama.cpp, image, video or audio input without `--mmproj`, or `--mmproj` without any of them), the recipe's tags or the Models. Fix the document, or the recipe if the runtime is what is wrong; a choice that changes a fact carries its own block. |
| `tools/recipes-cli nightly-checks` (`.github/workflows/nightly-checks.yml`), `tests/tools/test_nightly_checks.py` | A whole-tree check fails on main: the one `nightly-checks` issue names each failing check and its output (the recipes, Models or files it judges). Fix what it names with that check's row in this table; the issue closes on the next green run. A new `tools/recipes-cli check-*` goes into `recipe_tooling.nightly_checks.whole_tree`, or into `NOT_NIGHTLY` with its reason when it judges only added lines or a base comparison. |
| `tools/recipes-cli check-model-modalities`, `tests/recipes/test_model_modalities.py` | A Model's display (every Model, on pull requests and nightly) disagrees with its modalities (`image` ⇔ `image-understanding`, likewise audio and video; `text-generation` needs `text`) or with a serving recipe's API document: a chat route needs `chat` and `text-generation`, reasoning other than `none` needs `reasoning`, tools other than `none` need `tool-use`. Correct `display/models/<slug>.json`, or the API document if it claims what the launch does not serve. |
| `tools/recipes-cli check-platform-contracts`, `tests/qualification/test_platform_contracts.py` | A recipe uses a serving kind, interface adapter, API mode, reasoning-effort kind or Model source provider that a channel's `platform-features.json` (in its recipe-tools bundle) does not list, so that platform cannot execute it. On dev this fails: land the platform support in forge and let its release publish the bundle; there is no version table here. On stable it is a warning only (`--report-words`): a stable Controller withholds the recipe until it upgrades. Capabilities are never gated. The row also fires on a contracts major newer than the channel's `contract_major`: pin this commit in vonk-forge and release it first. |
| `validate-recipe-library` in `.github/workflows/platform-validate.yml` (one leg per channel) | Platform source/security/launcher/option compilation by the channel's own bundle. Repair the concrete refusal; producer-only success is insufficient. A leg that cannot fetch or verify its bundle (`tools/recipe-tools`, `tests/tools/test_recipe_tools.py`) fails that run only; rerun it once the channel answers. Never pin a forge commit or workflow instead. |

Recipe-specific regressions under `tests/test_<family or adapter>*.py` additionally
pin supported launch, model, cache, protocol and media behaviour. Find them with
`rg -l '<recipe-slug>|<adapter-path>' tests`; run them after touching that runtime,
and run the full suite to catch shared-context consumers. Never treat a narrow
subset as every catalog guard.

The required checks cover:

- Shared `ModelDefinition` and `RecipeDefinition` Pydantic validation for the
  catalog, exact Model resolution, and selected file IDs.
- Complete build and serving-fixture closure. Each recipe archive contains
  exactly one `recipe.json`, its exact Model snapshots, and required supporting
  files; member bytes and manifest digests agree.
- Deterministic package/index generation: CI builds the release asset set twice
  and requires identical bytes, derives family-aware coverage offline from
  the current catalog, and runs the platform validator on the built outputs.
  Contract changes also regenerate/check schemas and examples and exercise the
  standalone package.
- Focused adapter/build tests relevant to the change and `git diff --check`.

Retain representative serving tests. Vision tests need an image; audio/video/3D
jobs need valid input fixtures and output assertions. Decode encoded fixtures
to the payload expected by the runtime and bind the correct input slot.
Health checks alone do not demonstrate inference.

For runtime or filesystem changes, use the applicable container/Spark test
lane. On macOS, inspect `docker context show` and `docker info` and use the
intended OrbStack engine for container checks. Check non-root cache/temp writes
with a read-only root and restart reuse. Real GPU execution, multi-Spark
communication, and model quality require the relevant hardware. Record tests
that could not run and their missing inputs; do not manufacture passing
evidence or add an unrelated formal approval gate.

### Build-context files kept out of Git

`adapter-sources.json` declares build-context files whose bytes are served by the
mirror (`mirror` + SHA-256) instead of being committed: each blob's `size_bytes`,
optional upstream `origin` (tried after the mirror) and every repository path that
holds it, so one vendor archive several adapters share is declared once. The
package build places each path before reading contexts, so the source bundle, the
package and the recipe identity are the same as with the bytes committed, and a
Dockerfile keeps its own `sha256sum` check. Bytes are verified once, while
downloading; a fetch failure retries a bounded number of times and then fails the
build with each URL's evidence. Run `tools/fetch-adapter-sources` (with the
contracts dependencies, as below) to place them in a checkout.

To keep a new vendor file (an engine tarball, a vocabulary, a wheel) out of Git, put the
file at its path in the context and run
`tools/adapter-sources add <path>... [--origin <https URL>]` (needs `gh` signed in with
write access). It hashes each file once, uploads it to the `adapter-sources` release as
asset `<sha256>` unless it is already there, and only then writes or merges the manifest
entry. Files with identical bytes become one entry
with several paths; `--origin` (one distinct blob only) names where upstream publishes the
bytes: every download falls back to it, and `publish.yml` uploads the blob whenever the
mirror lacks it. A blob with
no origin stays visibly missing until someone with the bytes runs `add` again.

Vendor an upstream GitHub source as its pristine codeload archive
(`https://codeload.github.com/<repo>/tar.gz/<commit>`, unmodified), named after the commit
(`vendor/<name>-<commit>.tar.gz`) and declared with that URL as `--origin`; then
`tools/recipes-cli refresh-upstream` moves it with the pin, with no hand step. It declares the new
commit's archive with its codeload URL, undeclares the old path and moves every Dockerfile
statement of the old digest (the `sha256sum` line, an archive label). It uploads nothing: the
build falls back to the origin and the main publish run mirrors the blob. A trimmed,
re-packed or split archive, or one declared without an origin, is moved by hand: re-vendor it,
run `add`, and `unshare` the old path. A source whose archive exceeds the package's 12 MiB
source-file limit is not vendored: the Dockerfile fetches the codeload archive at build time and
checks its digest (declare `codeload.github.com` in `execution.build.network.hosts`), which the
refresh moves with the pin (`adapters/deepseek/ds4`). The refresh gives any adapter file named
after the pinned commit that it cannot move as a review reason, never a move that would not build. Assets are
never replaced or deleted; a mirror asset whose digest differs from its name is reported
and refused.

Producers declare instead of committing: `tools/recipes-cli kit-pins lock` mirrors the archive it
downloads, and `tools/recipes-cli materialize-protocol-wheel` declares the reviewed protocol wheel once,
with a path per consumer (`--check` accepts a path that holds the selected bytes or is
declared for them). It has no templates: each consumer's committed Dockerfile (and a
manifest that names the wheel) is the source. After a new wheel is selected in
`tools/protocol-wheel/selection.json`, the tool rewrites only the wheel filename and the
values the `io.vonk.agent-protocol.wheel-sha256` and `.source-commit` labels pin, wherever
they occur in the file; `--check` fails a consumer that names another wheel or value.
`add` also writes the `.gitignore` block that keeps declared paths out of commits.

What is declared: every file under `adapters/` that is binary and over 64 KiB, every
creator copy of 200 KiB or more (vendored kernels, patches, draft vocabularies; our own
`requirements.lock` files stay committed so their diffs stay reviewable), or any file over
1 MiB (vendored source tarballs and their split parts, tiktoken vocabularies, large
reference JSON, the protocol wheel, model assets), plus the synthetic canary's
package `tests/fixtures/canonical-synthetic-canary/package/canonical-synthetic-canary.tar.gz`
and its five third-party wheels in `.../context/wheels/` (declared with their PyPI `origin`).
The canary package changes with every contract major: rebuild it, then run
`tools/adapter-sources add` on its path. `tools/recipes-cli check-added-file-size` fails validate.yml and
the pre-commit hook on any added or changed file over 1 MiB, anywhere in the repository, and
its message names `tools/adapter-sources add`; there is no waiver, and files already in the
tree are not re-flagged. From a fork, a maintainer runs `add`
([Pull requests from a fork](#pull-requests-from-a-fork)). A declared path is ignored, not tracked: a fresh
clone lacks it, and a pull of the commit that stopped tracking a file deletes your copy.
The tools that read those paths place them again first, from the local cache or the
mirror (network): `tools/build-catalog-index`, `tools/recipes-cli check-build-context-sources`,
`tools/recipes-cli check-vendored-upstream`, `tools/recipes-cli check-recipe-api`, `tools/recipes-cli check-upstream-licences`,
`tools/recipes-cli kit-pins lock|check`, `tools/recipes-cli refresh-upstream` and `tools/recipes-cli materialize-protocol-wheel`. Tests read the placed tree, so before running a
single test file in such a checkout, place them with the contracts dependencies:
`uv run --python 3.14 --no-project --with-editable contracts python tools/fetch-adapter-sources`.

### Files several adapters share

A file several adapters carry byte for byte (a `peer_watch.py`, a `scan-sm121.py`, a creator
`LICENSE`, an engine launcher) is committed once under `adapters/_shared/` and listed in the
`shared` map of `adapter-sources.json` with every adapter path that holds it. The same
placement step writes each path from that copy, offline, with its executable bit, so the
build context, the package and the recipe identity are the same as with the copies
committed; `tools/recipes-cli check-vendored-upstream` still compares each placed creator copy with its
upstream. A placed path is ignored by Git like a mirrored one: edit the `adapters/_shared/`
file, never a placed copy, which the next placement overwrites. To share a new identical
copy, run `tools/adapter-sources share adapters/_shared/<file> <path>...`; it refuses a path
whose bytes or mode differ, so different creator files are never merged. To let one adapter
diverge, run `tools/adapter-sources unshare <path>...` (it drops the path from the map and the
`.gitignore` block and leaves the file in place) and commit the file there.
A changed shared file counts as a change to every adapter it is placed in, and so does a path
whose declaration names other content than at the merge base; a path that only
moved out of Git (placed with the same bytes and mode) counts as no change.
The media cap steps are the exception: each context commits a plain copy, so refresh PRs
stay independent, and `check-media-url-cap` checks its bytes against the one `_shared`
version ([Media downloads](#media-downloads)).

### Dependency locks and build-time smokes

For an adapter that installs Python dependencies, keep its authored input and
generated hash lock together, target the image's Python/ARM64/CUDA environment,
and install with `--require-hashes`. Regenerate with the command recorded in the
lock header rather than editing resolved hashes. For example,
`adapters/video/moss-vl-realtime/requirements.lock` records its exact
`uv pip compile` invocation for Python 3.12/aarch64 and cu130; it is not a macOS
lock. Resolve Python dependencies from the creator's stated stack (their
torch/CUDA versions), never by copying another recipe's lock; when a lock pins
torch over a base image that already ships torchvision, pin the matching
torchvision too (`tests/recipes/test_torchvision_pinned_with_torch.py`). Include the
lock and any vendored wheels/sources in build closure. Existing creator images
may already supply dependencies; do not reinstall a different engine over them
merely to impose a lock format. There is no global lock-format
guard: lock/content checks are recipe-specific, including
`tests/recipes/test_remote_code_build_smoke.py` and `tests/recipes/test_nemotron_omni_sglang_audio_lock.py`.

Python CUDA runtime bases need the host compiler/libc and Python headers that
Triton uses at inference time (`tests/recipes/test_job_runtime_toolchain.py`). Native
CUDA extensions need explicit target architecture/CUDA build verification
(`tests/recipes/test_cuda_extension_builds.py`). Audio paths using torchaudio 2.9+ need
a compatible pinned TorchCodec or an evidence-backed unused-audio exemption
(`tests/recipes/test_torchaudio_torchcodec.py`). Import native decoders during the image
build to catch missing wheels/shared libraries before qualification. Driverless
build smokes must not replace runtime engine-schema validation: retain the
installed engine's refusal before serving (`tests/recipes/test_trtllm_speculative_build_guard.py`).

The hosted image build runs `tools/prepare-remote-code-smoke` against its plan.
The smoke runs only where the image's Python stack can import model code: the build skips it with a notice when the image has no `python3` (exit 127; tessera) and the smoke skips itself when `transformers` is not importable (python3 only for a launcher; qwengb10). TensorFold and Hibana never load a model's Python files, whatever their image carries, so their recipes add nothing to it (`NO_MODEL_PYTHON_ENGINES`): add an engine there only when its source shows the same.
For every image whose Models select Python modules, it calls Transformers
`check_imports` inside the recipe's
installed environment on modules named by `auto_map` in the selected `config.json`,
`tokenizer_config.json`, `processor_config.json`, `preprocessor_config.json` and
`video_preprocessor_config.json`,
and fetches their relative imports (including processor dependencies) without
checking them, as Transformers does for a local model directory, before
pushing. vLLM and SGLang build registered architectures
natively, so their `AutoModel*` entries are checked only when a base or option
argument selects `model-impl` `transformers` or SGLang's ModelOpt quantization
load (`modelopt-*`, or `quantization` `modelopt`, `modelopt_fp8` or
`modelopt_mixed`); other engines check every entry. An unregistered
architecture's Transformers fallback is not checked and fails at load.
Engine plugins outside that graph belong to the engine's build/import checks.
For every vLLM image, with or without remote code, the installed vLLM also
parses the served Model's pinned `config.json` with `get_config`, staged with the
Model's other selected top-level JSON configuration files up to 1 MiB (a config
class may read them: Cohere ASR v2 refuses a directory without `processor_config.json`). The served
path is the one after `serve` or the `model` argument; an argv `/models` is the
endpoint role's first mount, as the Controller rewrites it, and a launcher's own
`vllm serve /models` stays `/models`. It is parsed with each `trust-remote-code`
value its base or option choices can start with, under the interpreter the
adapter's `/opt/vonk/bin/vllm` launcher names, then the `vllm` script's shebang,
then `python3`. Only `get_config` itself fails the build: an exception (with
vLLM's traceback) or a hang after vLLM imported (with its dumped stack, at the
parse bound). An interpreter that cannot run vLLM, or hangs before importing it,
yields to the next, and when none can the build prints a `::warning::`
naming the image, the interpreters and their statuses. A recipe whose served
path mounts no `config.json` is a plan `::notice::` and is not parsed. Downloads
retry transient network, 429 and 5xx errors with backoff; changed bytes fail at
once. (vLLM 0.30.0's own LagunaConfig rejected Laguna's nested RoPE under
Transformers 5.17 at start on hardware; this parse catches that class at build.)
The check fetches only pinned configs and source code and verifies the Model's
hash and size; it loads no weights and requires no GPU. Keep remote-code
dependencies hash-locked
and import native decoders during the Dockerfile build so missing wheels or
shared libraries fail before qualification.

### TensorFold CPU checks on Apple hosts

A Spark-built ARM64 binary may use SVE instructions that an Apple/OrbStack CPU
does not expose. If `tensorfold-native capabilities --json` exits with an illegal
instruction at an SVE instruction, run that same binary under QEMU's SVE-capable
CPU emulation. For the Mia DeepSeek 1017 image, set `RECIPE_IMAGE` to the locally
built image or its immutable published reference, then run:

```bash
docker run --rm --user 0 --entrypoint sh "$RECIPE_IMAGE" -ec '
  apt-get update -qq
  apt-get install --no-install-recommends -y qemu-user >/tmp/qemu-install.log
  runuser -u vonk -- qemu-aarch64 -cpu max \
    /opt/tensorfold/native/bin/tensorfold-native capabilities --json
'
```

This disposable diagnostic container installs the emulator and then executes
as the recipe's non-root user. It does not change the recipe image or production
CPU target. A successful capability response proves the binary can execute this
CPU path; CUDA, model loading, RoCE and inference still require Spark execution.

## 6. Generate, publish, and report

Commit authored sources only. `catalog-index.json`,
`qualification/qualification-index.json`, `packages/` and
`qualification/coverage/` are build outputs: Git ignores them, CI builds and
validates them for every pull request, and publication builds them from the
release commit. The release also ships `catalog-index-v2.schema.json`, the generated schema of the
`CatalogIndex` contract that `catalog-index.json` is built through, and
`future-canary-index.json`, the future vector (`tools/build-future-vector`): the index with an
unknown word at every closed-word site outside an execution document (the build fails if the contract reader does not keep it), an unknown field on every closed object and
one recipe entry with an unknown serving kind and one with an unknown API `mode`. A consumer reads it on its own release and must
keep every entry but that one; `tests/tools/test_future_vector.py` runs the same proof against the
contract reader, and a new tolerant site is found by the schema walk, never added by hand. The contract examples directory is an explicit input of `tools/build-future-vector`: each `recipe-<name>.json` with its `recipe-api-<name>.json` joins the vector as an entry, so a word no library recipe uses yet still has a site. Build them locally with one command when a tool or test outside
the suite needs them:

```bash
uv run --python 3.14 --no-project --with-editable contracts tools/build-catalog-index \
  --source-commit "$(git rev-parse HEAD)" --source-date-epoch "$(git show -s --format=%ct HEAD)"
```

It writes them in place, recording the given commit as `source_commit` and its
commit time as `updated_at`; the tool itself never runs Git.
`tools/recipes-cli build-family-aware-coverage` then derives the coverage matrix and report
into `qualification/coverage/`. The test suite builds its own copy once per
session in a temporary directory and never reads outputs from the checkout.

Every PR runs the whole `tests/` suite and every static gate; CI never selects tests by changed path, so run the targeted tests locally and let CI prove the rest.

For CI, signing, release bundle verification and integration procedure, follow
[AGENTS.md](../AGENTS.md#ci-and-publication). Build assets are not release evidence
until that procedure verifies the published bytes.

### Pull requests from a fork

A fork's pull request runs the same required checks with a read-only token, and
passes them when it changes no runtime image (a first-time contributor's runs wait
for a maintainer's approval). Two changes need write access a fork does not have:

- **A changed runtime image** (a new build key for a recipe: its Dockerfile, build
  context or pinned base images). The PR must build and push a GHCR candidate, which a
  fork cannot, so `recipe-images.yml` fails the required "Verify catalog index" with
  "Changed images need candidate push permission".
- **A file over 1 MiB** (see [Build-context files kept out of Git](#build-context-files-kept-out-of-git)).
  Leave it out of the commit and say in the PR where its bytes come from (an upstream
  URL); only a maintainer can run `tools/adapter-sources add`. Until that manifest entry
  lands, the checks that read the file stay red.

In both cases a maintainer pushes your branch to this repository (adding the manifest
entry if needed) and opens the PR from there; CI then completes.

### Prebuilt runtime images

Recipe runtime images are built in CI, not on a Spark.
`.github/workflows/recipe-images.yml` runs inside every publication (and by hand
for a backfill: `gh workflow run recipe-images.yml -f slugs=all`, or a list of
recipe ids). `tools/build-plan` derives each recipe's build key from recipe
inputs only (source bundle, pinned base images, base image, Dockerfile) and this
repository's `policy/build-policy.json` (validated once at load by `BuildPolicy`,
so a typo refuses instead of changing every key: the build options, security and Spark
build flags), and writes each build context exactly as the package carries it.
No Vonk Forge checkout or release takes part, so a platform release never
changes a key. Recipes that build the same context the same way share one key and
one build. Every publication reconciles all current keys against the registry,
including the first release of a new contract version. For each missing key,
a hosted `ubuntu-24.04-arm` runner builds the recipe image with those flags
and pushes it, unchanged (no platform layer), to the public package
`ghcr.io/<owner>/vonk-forge-recipe-<recipe-id>` as `build-v2-<key>` and
`<version>`; a key another recipe already has is copied, not rebuilt. The
platform supplies the run-time user, workdir and writable paths (`/outputs`,
the cache environment) when the container starts, so a Dockerfile never creates
them; the image provides its launcher under `/opt/vonk/bin`.

`tools/prebuilt-images resolve` then looks up every recipe's `build-v2-<key>`
digest, and the release index records it beside the recipe:

```json
"prebuilt_image": {
  "reference": "ghcr.io/carstvaartjes/vonk-forge-recipe-<recipe-id>@sha256:<digest>",
  "build_key": "<64 hex>"
}
```

The field is optional and covered by the same signed `SHA256SUMS` as the rest
of the index; Controllers that do not know it ignore it. A Controller pulls the
pinned digest for the recipe's content (verified once, at ingress) instead of
building on a Spark, so updating a running recipe needs no Spark build memory;
it never derives or compares the key. A recipe whose image is unavailable
publishes without this field and can use a Controller build. Publication
reports each such recipe as image pending in its job summary. The signed bundle
includes `plan.json`, binding the pending keys and recipe content identities to
the release. Deferred batches and the daily scheduled reconciliation build
missing keys and republish the pins.
A busy or failed registry lookup does not unpin a recipe: when its content digest and
source bundle equal the current published release's, `resolve` carries that
release's pin forward whatever its key (counted in the summary); changed input stays
pending. A recipe whose published pin is an image built before the key v2, of the
same content and source bundle, is adopted: `select` copies that digest to
`build-v2-<key>` (no build), so its hardware evidence, judged by image digest,
still applies.
Each build has a 360-minute deadline and failures remain visible in the run. Every
ghcr.io call (login, base pull, push, tag copy, inspect) and the build run under
`with_retry` (`.github/scripts/with-retry.sh`: three attempts, backoff with
jitter, a retry starts only if it still fits the deadline), so one registry blip
does not fail a build that already succeeded.
Publication still fails for missing artifacts, mismatched source identities,
invalid digests or an index that differs from a resolved pin.
The plan, index and publication must name the same source commit; verification
runs before signing or changing the release. A backfill run republishes when it
finishes so the index picks up the new digests. The recipe `content_sha256`
identifies its JSON document, not the adapter source or image; an adapter-only
fix changes the package identity and the signed index image reference while the
recipe JSON digest can remain unchanged. The signed index and package manifest
carry `source_bundle_sha256`, the normalized source manifest digest verified at
package ingress and carried into build and qualification identities. A context
change invalidates an unchanged recipe's old build and verdict, including
recipes built on a Spark without a published image. Acceptance revalidates that
context identity so a concurrent library refresh requires a fresh plan.

Roll out this format by publishing the signed library first, then deploying
the Controller that requires the context identity. The preceding Controller
accepts the additional index and manifest fields and derives the same context
identity at ingress; the new Controller rejects a publication missing that
identity. Verify the new library syncs on the running Controller before its
upgrade. Keep one current contract; this deploy order needs no alternate reader.

The qualification authority is derived, never committed. Coverage builds it in
memory from the generated catalog; `tools/recipes-cli build-qualification-authority` can
write it with `--output-dir`. Author its inputs as specified in section 5.

Use [the repository gates](../AGENTS.md#setup-and-producer-gates), then push and
integrate only within the requested scope. Report added/updated/unchanged
recipes, checked/retained pins and reasons, checks, exact source/package/image
identities and remaining hardware work. Include sources that could not be checked in the report.
