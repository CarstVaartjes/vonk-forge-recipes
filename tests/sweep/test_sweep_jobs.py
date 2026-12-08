"""Job recipes: the job smoke, its media outputs, and job recipes always tested."""

from __future__ import annotations

import base64
import io
import json
import shutil
import struct
import subprocess
import warnings
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from repo_root import FIXTURES, ROOT
from sweep_fakes import FakeModel, FakeRecipe, make_sweep
from test_three_d_glb_validation import CONTEXTS, Glb, load_validator

from recipe_tooling.qualification.status import QualificationGlbProfile
from spark_sweep import job_media, verdict
from spark_sweep.catalog import Fleet, Presence, parse_recipe, serving_run
from spark_sweep.definitions import Definitions
from spark_sweep.job_assertions import EVALUATED, NOT_EVALUATED, Output, evaluate
from spark_sweep.smoke import AssertionFailed
from spark_sweep.smoke_job import _tail, job_budget_seconds, smoke_job
from spark_sweep.sweep_support import IDENTICAL_EXIT_LIMIT, PLATFORM_SKIP
from spark_sweep.vonkctl import Vonkctl

# ----------------------------------------------------------------------------
# A job recipe's smoke: readiness by a held run, one artifact job, its output assertions.


# An OCR artifact job with a document-archive output: the definition the withdrawn
# HunyuanOCR recipe carried, kept as test data so the job smoke stays exercised.
OCR = "vonk-forge/ocr-document-job"


_CATALOG = Definitions.load()


DEFINITIONS = Definitions(
    {
        **_CATALOG.document,
        "recipes": {
            **_CATALOG.document["recipes"],
            OCR: json.loads(
                (ROOT / "tests/fixtures/sweep-job-document-archive.json").read_text(
                    encoding="utf-8"
                )
            ),
        },
    },
    _CATALOG.root,
)


def _recipe(key: str = OCR, adapter: str = "artifact-job") -> Any:
    row = {
        "selector": key,
        "projected": {"interfaces": [{"adapter": adapter, "model_aliases": ["ocr"]}]},
    }
    recipe = parse_recipe(row)
    assert recipe is not None
    assert recipe.is_job
    return recipe


def _archive(**manifest_overrides: Any) -> bytes:
    spec = DEFINITIONS.artifact(OCR)
    assert spec is not None
    (assertion,) = [a for a in spec["assertions"] if a["kind"] == "document-archive"]
    manifest = {
        **assertion["manifest_equals"],
        "sampling": assertion["sampling_equals"],
        "documents": [
            {
                "characters": 9,
                "early_stopped_tail_repetition": False,
                "input": assertion["input_name"],
                "output": assertion["output_name"],
            }
        ],
        **manifest_overrides,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        archive.writestr(assertion["output_name"], "Digit: 7\n")
    return buffer.getvalue()


class Controller:
    """A scripted ``vonkctl job``: each step answers from its queue, in order."""

    def __init__(
        self,
        output: bytes = b"",
        evidence: tuple[int, Any] | None = None,
        **answers: Sequence[tuple[int, Any]],
    ) -> None:
        self.output = output
        # ``vonkctl fleet evidence``: (exit code, bundle written to --output or error).
        self.evidence = evidence
        self.answers = {step: list(queue) for step, queue in answers.items()}
        self.calls: list[list[str]] = []
        self.binding: dict[str, Any] = {}

    def __call__(self, argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
        args = list(argv[3:])  # vonkctl --json --no-input ...
        if args[:2] == ["fleet", "evidence"] and self.evidence is not None:
            self.calls.append(args)
            code, answer = self.evidence
            if code != 0:
                return code, json.dumps(answer), ""
            Path(args[args.index("--output") + 1]).write_text(json.dumps(answer))
            document = {"operation_id": args[2], "attempt": 1, "output": "x"}
            return 0, json.dumps(document), ""
        assert args[:1] == ["job"]
        self.calls.append(args[1:])
        step = args[1]
        if step == "create":
            self.binding = json.loads(Path(args[args.index("--file") + 1]).read_text())
        if step == "download":
            path = Path(args[args.index("--output") + 1]) / "output.zip"
            path.write_bytes(self.output)
            document: Any = {"files": [{"name": "output.zip", "path": str(path)}]}
            return 0, json.dumps(document), ""
        queue = self.answers[step]
        code, document = queue.pop(0) if len(queue) > 1 else queue[0]
        return code, json.dumps(document), ""

    @property
    def steps(self) -> list[str]:
        return [call[0] for call in self.calls]


JOB = {"id": "11111111-1111-4111-8111-111111111111", "run_id": "run-1"}


OUTPUT = [{"name": "output.zip", "media_type": "application/zip"}]


def _job(state: str | None, **fields: Any) -> tuple[int, dict[str, Any]]:
    return 0, {**JOB, "state": state, **fields}


def _smoke(controller: Controller, *, clock: list[float] | None = None) -> Any:
    clock = clock if clock is not None else [0.0]

    def sleep(seconds: float) -> None:
        clock[0] += seconds

    return smoke_job(
        _recipe(),
        DEFINITIONS,
        Vonkctl("vonkctl", runner=controller),
        "run-1",
        "lane-1",
        sleep=sleep,
        now=lambda: clock[0],
    )


def test_a_job_is_created_submitted_followed_downloaded_and_its_outputs_hold() -> None:
    controller = Controller(
        _archive(),
        create=[_job(None, preparation="ready")],
        submit=[_job("queued")],
        detail=[
            _job("running"),
            _job(
                "succeeded",
                output_files=OUTPUT,
                result_evidence={"elapsed_milliseconds": 5},
            ),
        ],
    )
    result = _smoke(controller)
    assert result.ok, result.failure
    assert controller.steps == ["create", "submit", "detail", "detail", "download"]
    create, submit = controller.calls[0], controller.calls[1]
    assert create[create.index("--run") + 1] == "run-1"
    assert submit[1] == JOB["id"]
    # The binding names the definition's fixture as the input, under its own file name.
    assert controller.binding["create"]["interface"] == "artifact-job"
    assert controller.binding["create"]["inputs"] == [
        {"slot": "document", "name": "digit7.png"}
    ]
    assert list(controller.binding["input_paths"]) == ["digit7.png"]
    (case,) = result.cases
    assert case["job_id"] == JOB["id"]
    assert case["elapsed_ms"] == 5
    assert "not_evaluated" not in case


def test_a_smoked_again_job_reconnects_with_the_same_request_keys() -> None:
    def keys() -> list[str]:
        controller = Controller(
            _archive(),
            create=[_job("succeeded", output_files=OUTPUT)],
        )
        assert _smoke(controller).ok
        assert controller.steps == [
            "create",
            "download",
        ]  # already submitted: no resubmit
        create = controller.calls[0]
        return [create[create.index("--request-key") + 1]]

    assert keys() == keys()


def test_a_draft_left_by_an_interrupted_create_is_uploaded_before_submit() -> None:
    controller = Controller(
        _archive(),
        create=[_job(None, preparation="draft")],
        upload=[_job(None, preparation="ready")],
        submit=[_job("succeeded", output_files=OUTPUT)],
    )
    assert _smoke(controller).ok
    assert controller.steps == ["create", "upload", "submit", "download"]


def test_an_output_that_misses_its_assertion_fails_the_recipe() -> None:
    controller = Controller(
        _archive(model="someone/else"),
        create=[_job(None, preparation="ready")],
        submit=[_job("succeeded", output_files=OUTPUT)],
    )
    result = _smoke(controller)
    assert result.failure is not None
    assert result.failure.klass == "smoke-assertion"
    assert result.failure.evidence["assertion"] == "document-archive"
    assert verdict.disposition(result.failure) is verdict.Disposition.FAIL


@pytest.mark.parametrize(
    ("ended", "outcome"),
    [
        (_job("failed", status_reason="exit 1"), verdict.Disposition.FAIL),
        (
            _job("failed", result_evidence={"failure_kind": "agent-lease-expired"}),
            verdict.Disposition.OBSERVE,
        ),
        (
            _job("failed", result_evidence={"active_scope_may_remain": True}),
            verdict.Disposition.OBSERVE,
        ),
        (_job("cancelled"), verdict.Disposition.OBSERVE),
        (_job("needs-operator"), verdict.Disposition.OBSERVE),
    ],
)
def test_a_job_that_ends_unsuccessfully_is_the_recipes_only_without_a_platform_cause(
    ended: tuple[int, dict[str, Any]], outcome: verdict.Disposition
) -> None:
    controller = Controller(create=[_job(None, preparation="ready")], submit=[ended])
    result = _smoke(controller)
    assert result.failure is not None
    assert verdict.disposition(result.failure) is outcome
    assert result.failure.evidence["job_id"] == JOB["id"]
    assert "download" not in controller.steps


OPERATION = "22222222-2222-4222-8222-222222222222"


def _bundle(stderr: str, exit_code: int | None = None) -> dict[str, Any]:
    """A ``vonkctl fleet evidence`` bundle (schema 2): the exit code is typed."""
    tail = {"truncated": False, "dropped_bytes": 0, "dropped_lines": 0}
    return {
        "schema_version": 2,
        "context": {"operation_id": OPERATION, "attempt": 1},
        "error_code": "recipe_job_run_failed",
        "summary": "job adapter exited unsuccessfully",
        "exit_code": exit_code,
        "diagnostics": {
            "stdout": {"text": "", **tail},
            "stderr": {"text": stderr, **tail},
            # Text that looks like an exit code is never read as one.
            "preflight": [{"name": "exit_code", "value": "99"}],
        },
    }


def test_a_failed_job_carries_its_exit_code_and_stderr_tail() -> None:
    stderr = "x" * 5000 + "\n/opt/vonk/bin/comfyui-job: 1: not found\n"
    controller = Controller(
        evidence=(0, _bundle(stderr, exit_code=127)),
        create=[_job(None, preparation="ready")],
        submit=[_job("failed", operation_id=OPERATION, status_reason="exit")],
    )
    result = _smoke(controller)
    assert result.failure is not None
    assert verdict.disposition(result.failure) is verdict.Disposition.FAIL
    proof = result.failure.evidence
    assert proof["exit_code"] == 127
    assert proof["stderr_tail"].endswith("comfyui-job: 1: not found\n")
    assert len(proof["stderr_tail"].encode()) <= 2048
    assert proof["evidence_ref"] == {"operation_id": OPERATION, "attempt": 1}
    assert "evidence_unavailable" not in proof
    assert controller.calls[-1][:3] == ["fleet", "evidence", OPERATION]


def test_a_failed_stderr_keeps_the_platforms_head_and_tail_within_the_bound() -> None:
    head = "ImportError: libxcb.so.1: cannot open shared object file\n"
    stderr = head + "[90000 bytes omitted]\n" + "y" * 5000 + "\nlast line\n"
    controller = Controller(
        evidence=(0, _bundle(stderr, exit_code=1)),
        create=[_job(None, preparation="ready")],
        submit=[_job("failed", operation_id=OPERATION, status_reason="exit")],
    )
    result = _smoke(controller)
    assert result.failure is not None
    kept = result.failure.evidence["stderr_tail"]
    assert kept.startswith("ImportError: libxcb.so.1")
    assert "\n[90000 bytes omitted]\n" in kept
    assert kept.endswith("last line\n")
    assert len(kept.encode()) <= 2048


@pytest.mark.parametrize(
    "head",
    ["", "h" * 700, "é" * 400 + "\n", "no newline " * 60],
)
def test_the_stderr_bound_holds_for_any_head(head: str) -> None:

    text = head + "\n[7 bytes omitted]\n" + "t" * 4000 + "\nend\n"
    kept = _tail(text)
    assert len(kept.encode()) <= 2048
    assert kept.endswith("end\n")
    assert kept.startswith(head[:100].rstrip("\n")[:100])
    assert ("\n[7 bytes omitted]\n" in kept) or kept.startswith("[7 bytes omitted]\n")


@pytest.mark.parametrize("status", [404, 500])
def test_an_evidence_read_that_fails_never_changes_the_verdict(status: int) -> None:
    error = {
        "error_type": "control_api",
        "code": "controller.not_found" if status == 404 else "controller.error",
        "status": status,
    }
    ended = _job("failed", operation_id=OPERATION, status_reason="exit")
    controller = Controller(
        evidence=(1, error),
        create=[_job(None, preparation="ready")],
        submit=[ended],
    )
    result = _smoke(controller)
    assert result.failure is not None
    assert verdict.disposition(result.failure) is verdict.Disposition.FAIL
    assert result.failure.klass == verdict.JOB_FAILED
    assert result.failure.evidence["evidence_unavailable"]
    assert result.failure.evidence["evidence_ref"] == {"operation_id": OPERATION}
    assert "stderr_tail" not in result.failure.evidence


def test_a_deferred_job_keeps_its_evidence_and_stays_observed() -> None:
    ended = _job(
        "failed",
        operation_id=OPERATION,
        result_evidence={"failure_kind": "agent-lease-expired"},
    )
    controller = Controller(
        evidence=(0, _bundle("lease lost\n")),
        create=[_job(None, preparation="ready")],
        submit=[ended],
    )
    result = _smoke(controller)
    assert result.failure is not None
    assert verdict.disposition(result.failure) is verdict.Disposition.OBSERVE
    assert result.failure.evidence["stderr_tail"] == "lease lost\n"
    # No typed exit code in the bundle: none is claimed, whatever the text says.
    assert "exit_code" not in result.failure.evidence


def test_a_controller_refusal_is_a_wait_never_a_verdict() -> None:
    refusal = _cli_error(503, "controller.unavailable", "retry")
    controller = Controller(create=[(2, refusal)])
    result = _smoke(controller)
    assert result.failure is not None
    assert verdict.disposition(result.failure) is verdict.Disposition.WAIT


def _cli_error(status: int, code: str, decision: str, **fields: Any) -> dict[str, Any]:
    """The ``vonkctl --json`` document of a Controller HTTP answer (its ErrorContext)."""
    return {
        "error_type": "control_api",
        "code": code,
        "detail": "artifact input slot ids are not canonical",
        "http_status": status,
        "source": "remote_rejection",
        "retryable": status == 429 or status >= 500,
        "decision": decision,
        **fields,
    }


REFUSED = _cli_error(409, "controller.conflict", "exit")


@pytest.mark.parametrize("step", ["create", "upload"])
def test_a_final_refusal_of_the_recipes_job_request_fails_the_recipe_at_once(
    step: str,
) -> None:
    answers: dict[str, Any] = {"create": [(2, REFUSED)]}
    if step == "upload":
        answers = {
            "create": [_job(None, preparation="draft")],
            "upload": [(2, REFUSED)],
        }
    controller = Controller(**answers)
    result = _smoke(controller)
    assert result.failure is not None
    assert result.failure.klass == "recipe-data"
    assert verdict.disposition(result.failure) is verdict.Disposition.FAIL
    assert result.failure.evidence["case"] == f"job.{step}"
    assert result.failure.code == "controller.conflict"
    assert result.failure.evidence["body"]  # the Controller's reply is kept as evidence
    assert "submit" not in controller.steps


@pytest.mark.parametrize(
    "answer",
    [
        _cli_error(503, "controller.unavailable", "retry"),
        _cli_error(409, "controller.conflict", "defer", retry_after_seconds=5),
    ],
)
def test_a_job_request_the_controller_may_still_take_is_not_a_verdict(
    answer: dict[str, Any],
) -> None:
    result = _smoke(Controller(create=[(2, answer)]))
    assert result.failure is not None
    assert verdict.disposition(result.failure) is verdict.Disposition.WAIT


@pytest.mark.parametrize(
    "answer",
    [
        _cli_error(404, "controller.not_found", "exit"),
        _cli_error(403, "controller.request_rejected", "exit"),
        {"error_type": "control_api", "code": "control.api_error", "detail": "x"},
    ],
)
def test_a_reply_with_no_typed_wait_is_observed_and_bounded_not_waited_on(
    answer: dict[str, Any],
) -> None:
    result = _smoke(Controller(create=[(2, answer)]))
    assert result.failure is not None
    assert result.failure.klass == verdict.UNTYPED_REPLY
    assert verdict.disposition(result.failure) is verdict.Disposition.OBSERVE


def test_a_refused_submit_names_no_recipe_data_and_is_not_a_verdict() -> None:
    controller = Controller(
        create=[_job(None, preparation="ready")], submit=[(2, REFUSED)]
    )
    result = _smoke(controller)
    assert result.failure is not None
    assert verdict.disposition(result.failure) is verdict.Disposition.OBSERVE


def test_a_transient_refusal_while_following_keeps_following() -> None:
    refusal = {"error_type": "control_api", "code": "controller.transport_timeout"}
    controller = Controller(
        _archive(),
        create=[_job(None, preparation="ready")],
        submit=[_job("queued")],
        detail=[(2, refusal), _job("succeeded", output_files=OUTPUT)],
    )
    assert _smoke(controller).ok


def test_a_detail_read_with_no_document_keeps_following_the_job() -> None:
    controller = Controller(
        _archive(),
        create=[_job(None, preparation="ready")],
        submit=[_job("queued")],
        detail=[(124, None), _job("succeeded", output_files=OUTPUT)],
    )
    assert _smoke(controller).ok


def test_a_create_with_no_document_is_a_wait_not_an_attempt() -> None:
    result = _smoke(Controller(create=[(124, None)]))
    assert result.failure is not None
    assert verdict.disposition(result.failure) is verdict.Disposition.WAIT


def test_a_job_that_never_ends_within_its_own_timeout_is_observed_again() -> None:
    controller = Controller(
        create=[_job(None, preparation="ready")],
        submit=[_job("queued")],
        detail=[_job("running")],
    )
    result = _smoke(controller)
    assert result.failure is not None
    assert result.failure.code == "job.not_ended"
    assert verdict.disposition(result.failure) is verdict.Disposition.OBSERVE


@pytest.mark.parametrize("state", ["needs-operator", "cancelled"])
def test_a_waiting_or_cancelled_job_ends_the_wait_at_once(state: str) -> None:
    clock = [0.0]
    controller = Controller(
        create=[_job(None, preparation="ready")],
        submit=[_job("queued")],
        detail=[_job(state)],
    )
    result = _smoke(controller, clock=clock)
    assert result.failure is not None
    assert result.failure.code == f"job.{state}"
    assert result.failure.code != "job.not_ended"
    assert clock[0] < job_budget_seconds({"timeout_seconds": 0})
    assert verdict.disposition(result.failure) is verdict.Disposition.OBSERVE


def test_a_job_recipe_without_a_definition_is_recipe_data() -> None:
    result = smoke_job(
        _recipe("vonk-forge/no-such-job"),
        DEFINITIONS,
        Vonkctl("vonkctl", runner=Controller()),
        "run-1",
        "lane-1",
    )
    assert result.failure is not None
    assert result.failure.klass == "recipe-data"


# -- assertions ------------------------------------------------------------------------
def _png(width: int, height: int) -> bytes:
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + header + b"\0" * 4


def test_structural_and_image_assertions() -> None:
    outputs = [Output("a.png", "image/png", _png(64, 32))]
    assertions = [
        {"kind": "file-count", "exact": 1},
        {"kind": "file-names", "exact": ["a.png"]},
        {"kind": "media-type", "allowed": ["image/png"]},
        {"kind": "media-type-counts", "counts": {"image/png": 1}},
        {"kind": "minimum-bytes", "value": 22},
        {"kind": "format", "format": "png"},
        {
            "kind": "image-metadata",
            "media_type": "image/png",
            "width": 64,
            "height": 32,
        },
    ]
    assert evaluate(assertions, outputs) == {}
    with pytest.raises(AssertionFailed) as missed:
        evaluate(
            [{"kind": "image-metadata", "media_type": "image/png", "width": 65}],
            outputs,
        )
    assert missed.value.kind == "image-metadata"
    with pytest.raises(AssertionFailed):
        evaluate([{"kind": "format", "format": "mp4"}], outputs)


def test_json_document_checks_required_keys_and_top_level_equals() -> None:
    assertion = {
        "kind": "json-document",
        "media_type": "application/json",
        "required_keys": ["style", "frames"],
        "equals": {"style": "walk"},
    }

    def output(content: bytes) -> list[Output]:
        return [Output("m.json", "application/json", content)]

    assert evaluate([assertion], output(b'{"style": "walk", "frames": 3}')) == {}
    for content in (
        b'{"style": "walk"}',
        b'{"style": "run", "frames": 3}',
        b'["style", "frames"]',
        b"not json",
    ):
        with pytest.raises(AssertionFailed) as missed:
            evaluate([assertion], output(content))
        assert missed.value.kind == "json-document"
    with pytest.raises(AssertionFailed):
        evaluate([assertion], [Output("m.png", "image/png", b"{}")])


@pytest.mark.parametrize(
    "payload",
    [
        b'{"style": "walk", "frames": [NaN]}',
        b'{"style": "walk", "frames": Infinity}',
        b'{"style": "walk", "frames": -Infinity}',
        b'{"style": "walk", "style": "walk", "frames": 3}',
    ],
)
def test_json_is_read_as_strictly_as_the_platform_reads_it(payload: bytes) -> None:
    """NaN, Infinity and duplicate keys fail the platform's parse, so they fail here."""
    output = [Output("m.json", "application/json", payload)]
    with pytest.raises(AssertionFailed) as missed:
        evaluate([{"kind": "json-document", "required_keys": ["style"]}], output)
    assert missed.value.kind == "json-document"
    with pytest.raises(AssertionFailed):
        evaluate([{"kind": "format", "format": "json"}], output)


def test_json_document_checks_every_selected_output() -> None:
    good = Output("a.json", "application/json", b'{"style": "walk"}')
    bad = Output("b.json", "application/json", b'{"style": "run"}')
    with pytest.raises(AssertionFailed):
        evaluate([{"kind": "json-document", "equals": {"style": "walk"}}], [good, bad])


def test_the_document_archive_manifest_is_read_strictly() -> None:
    spec = DEFINITIONS.artifact(OCR)
    assert spec is not None
    (assertion,) = [a for a in spec["assertions"] if a["kind"] == "document-archive"]
    valid = Output("d.zip", "application/zip", _archive())
    assert evaluate([assertion], [valid]) == {}
    with pytest.raises(AssertionFailed):
        evaluate(
            [assertion],
            [Output("d.zip", "application/zip", _archive(extra=float("nan")))],
        )


# -- zip-entries -----------------------------------------------------------------------
MOTION = {
    "kind": "zip-entries",
    "media_type": "application/zip",
    "exact_names": ["motion.bvh", "motion.npz"],
    "allowed_suffixes": [".bvh", ".npz"],
    "minimum_entries": 2,
    "nonempty": True,
}


def _zip(
    entries: Sequence[tuple[str, bytes]] = (
        ("motion.bvh", b"HIERARCHY"),
        ("motion.npz", b"PK"),
    ),
    *,
    compression: int = zipfile.ZIP_STORED,
    edit: Any = None,
) -> bytes:
    """An archive of ``entries``; ``edit`` may change the entries' ZipInfo before it is closed."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        with warnings.catch_warnings():  # a duplicate name is the point of one case
            warnings.simplefilter("ignore", UserWarning)
            for name, data in entries:
                # A fixed timestamp keeps the bytes, and so the parametrize ids
                # built from them, identical in every xdist worker.
                info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = compression
                info.external_attr = 0o600 << 16
                archive.writestr(info, data)
        if edit is not None:
            edit(archive.infolist())
    return buffer.getvalue()


def _check(content: bytes, **fields: Any) -> dict[str, str]:
    assertion = {"kind": "zip-entries", **fields}
    return evaluate([assertion], [Output("motion.zip", "application/zip", content)])


def test_a_zip_with_the_declared_entries_passes_and_is_evaluated() -> None:
    assert _check(_zip(), **{k: v for k, v in MOTION.items() if k != "kind"}) == {}
    assert (
        _check(
            _zip(compression=zipfile.ZIP_DEFLATED),
            exact_names=["motion.bvh", "motion.npz"],
        )
        == {}
    )


def test_a_zip_entries_assertion_without_fields_asks_for_one_entry() -> None:
    """Every field is optional: the defaults are any names, one entry, any suffix, empties allowed."""
    assert _check(_zip([("a.bin", b"")])) == {}
    with pytest.raises(AssertionFailed, match="no files"):
        _check(_zip([]))


@pytest.mark.parametrize(
    ("content", "fields", "message"),
    [
        (_zip([("motion.npz", b"PK"), ("motion.bvh", b"H")]), MOTION, "entry names"),
        (_zip([("motion.bvh", b"H")]), MOTION, "entry names"),
        (_zip(), {"minimum_entries": 3}, "entry count"),
        (_zip(), {"allowed_suffixes": [".bvh"]}, "entry suffix"),
        (_zip([("motion.bvh", b"")]), {"nonempty": True}, "empty entry"),
    ],
)
def test_each_zip_entries_field_fails_the_recipe_on_a_miss(
    content: bytes, fields: dict[str, Any], message: str
) -> None:
    with pytest.raises(AssertionFailed, match=message) as missed:
        _check(content, **fields)
    assert missed.value.kind == "zip-entries"


def test_only_nonempty_true_rejects_an_empty_entry() -> None:
    assert _check(_zip([("a.bin", b"")]), nonempty=False) == {}


def test_zip_entries_checks_only_the_selected_media_type() -> None:
    other = Output("m.json", "application/json", b"{}")
    zipped = Output("m.zip", "application/zip", _zip())
    assert evaluate([MOTION], [other, zipped]) == {}
    with pytest.raises(AssertionFailed, match="selected no output"):
        evaluate([MOTION], [other])


def _declare(**sizes: int) -> Any:
    def edit(infos: list[zipfile.ZipInfo]) -> None:
        for name, value in sizes.items():
            setattr(infos[0], name, value)

    return edit


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (_zip([("../motion.bvh", b"H")]), "unsafe entry"),
        (_zip([("/motion.bvh", b"H")]), "unsafe entry"),
        (_zip([("a/../../b", b"H")]), "unsafe entry"),
        (_zip([("a\\b", b"H")]), "unsafe entry"),
        (_zip([("dir/", b"")]), "unsafe entry"),
        (
            _zip(edit=lambda i: setattr(i[0], "flag_bits", i[0].flag_bits | 0x1)),
            "unsafe entry",
        ),
        (
            _zip(edit=lambda i: setattr(i[0], "external_attr", 0o120777 << 16)),
            "unsafe entry",
        ),
        (_zip([("a", b"1"), ("a", b"2")]), "duplicate entries"),
        (_zip(edit=_declare(file_size=129 * 1024**2)), "expansion is unsafe"),
        (
            _zip(edit=_declare(file_size=100_000_000, compress_size=1)),
            "expansion is unsafe",
        ),
        (_zip(edit=_declare(compress_size=0)), "expansion is unsafe"),
    ],
)
def test_an_unsafe_zip_is_a_miss_and_never_extracted(
    content: bytes, message: str
) -> None:
    with pytest.raises(AssertionFailed, match=message) as missed:
        _check(content)
    assert missed.value.kind == "zip-entries"


def _corrupt(content: bytes, at: int) -> bytes:
    return content[:at] + bytes([content[at] ^ 0xFF]) + content[at + 1 :]


def _first_data(name: str) -> int:
    """Where the first entry's data starts: a 30-byte local header and its name."""
    return 30 + len(name)


@pytest.mark.parametrize(
    "content",
    [
        b"not a zip at all",
        _zip()[:-10],
        _corrupt(_zip(), _first_data("motion.bvh")),
        _corrupt(
            _zip([("a", b"x" * 4096)], compression=zipfile.ZIP_DEFLATED),
            _first_data("a") + 1,
        ),
    ],
    ids=["not-a-zip", "truncated", "crc-mismatch", "damaged-deflate"],
)
def test_a_corrupt_zip_is_a_miss_not_a_crash(content: bytes) -> None:
    with pytest.raises(AssertionFailed) as missed:
        _check(content)
    assert missed.value.kind == "zip-entries"


def test_every_assertion_kind_the_definitions_use_is_decided_or_named_not_evaluated() -> (
    None
):
    """A new kind in a definition must be added to one of the two sets, never silently passed."""
    assert not EVALUATED & NOT_EVALUATED
    used = {
        assertion["kind"]
        for spec in DEFINITIONS.document["recipes"].values()
        for assertion in [*spec.get("assertions", [])]
        + [a for case in spec.get("cases", []) for a in case.get("assertions", [])]
    }
    assert used <= EVALUATED | NOT_EVALUATED, used - EVALUATED - NOT_EVALUATED


def test_every_glb_profile_the_definitions_use_is_a_contract_profile() -> None:
    """A misspelt profile fails here, not on hardware after the job ran."""
    used = {
        assertion.get("profile", QualificationGlbProfile.TRIANGLE_MESH)
        for spec in DEFINITIONS.document["recipes"].values()
        for assertion in [*spec.get("assertions", [])]
        + [a for case in spec.get("cases", []) for a in case.get("assertions", [])]
        if assertion["kind"] == "glb-structure"
    }
    assert used, "no definition declares a glb-structure assertion"
    assert used <= set(QualificationGlbProfile), used - set(QualificationGlbProfile)


# -- readiness -------------------------------------------------------------------------
def _fleet(route_state: str, healthy: bool = True) -> Fleet:
    return Fleet(
        (), (Presence("spk_a", "ocr", "run-1", healthy, route_state, "running"),)
    )


def test_a_job_run_serves_while_held_with_its_route_withdrawn() -> None:
    assert serving_run(_fleet("withdrawn"), "ocr", ["spk_a"], 1, job=True) == "run-1"
    # Before vonk-forge #1494 a held job run reads unhealthy: not ready, never a guess.
    assert (
        serving_run(_fleet("withdrawn", healthy=False), "ocr", ["spk_a"], 1, job=True)
        is None
    )
    assert serving_run(_fleet("published"), "ocr", ["spk_a"], 1, job=True) is None
    # A service run still needs its published route.
    assert serving_run(_fleet("withdrawn"), "ocr", ["spk_a"], 1) is None
    assert serving_run(_fleet("published"), "ocr", ["spk_a"], 1) == "run-1"


# ----------------------------------------------------------------------------
# A job's media outputs: a GLB's triangle meshes, an MP4's metadata, a realtime transcript.


# -- glb-structure -----------------------------------------------------------------------
TRIANGLE_MESH = {"kind": "glb-structure", "profile": "triangle-mesh"}


def _glb(*, textured: bool = False, skinned: bool = False, **overrides: Any) -> bytes:
    """One indexed triangle: a FLOAT VEC3 POSITION and three UNSIGNED_SHORT indices.

    ``skinned`` binds it to a one-joint skin with JOINTS_0 and WEIGHTS_0.
    """
    positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    indices = struct.pack("<3H", 0, 1, 2) + b"\0\0"
    uv = struct.pack("<6f", 0, 0, 1, 0, 0, 1)
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    joints = struct.pack("<12B", *[0] * 12)
    weights = struct.pack("<12f", *[1, 0, 0, 0] * 3)
    blob = positions + indices + (uv + png if textured else b"")
    blob += joints + weights if skinned else b""
    document: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36, "target": 34962},
            {"buffer": 0, "byteOffset": 36, "byteLength": 6, "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            },
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    if textured:
        document["bufferViews"] += [
            {"buffer": 0, "byteOffset": 44, "byteLength": len(uv)},
            {"buffer": 0, "byteOffset": 68, "byteLength": len(png)},
        ]
        document["accessors"].append(
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2"}
        )
        document["meshes"][0]["primitives"][0].update(
            attributes={"POSITION": 0, "TEXCOORD_0": 2}, material=0
        )
        document["materials"] = [
            {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
        ]
        document["textures"] = [{"source": 0}]
        document["images"] = [{"bufferView": 3, "mimeType": "image/png"}]
    if skinned:
        document["bufferViews"] += [
            {"buffer": 0, "byteOffset": 44, "byteLength": 12, "target": 34962},
            {"buffer": 0, "byteOffset": 56, "byteLength": 48, "target": 34962},
        ]
        document["accessors"] += [
            {"bufferView": 2, "componentType": 5121, "count": 3, "type": "VEC4"},
            {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"},
        ]
        document["meshes"][0]["primitives"][0]["attributes"].update(
            JOINTS_0=2, WEIGHTS_0=3
        )
        document["nodes"] = [{"mesh": 0, "skin": 0}, {"name": "root"}]
        document["scenes"] = [{"nodes": [0, 1]}]
        document["skins"] = [{"joints": [1]}]
    document.update(overrides)
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<II", len(text), 0x4E4F534A) + text
    body += struct.pack("<II", len(blob), 0x004E4942) + blob
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _glb_output(content: bytes) -> list[Output]:
    return [Output("mesh.glb", "model/gltf-binary", content)]


def test_a_glb_with_a_triangle_mesh_holds() -> None:
    assertions = [
        {"kind": "format", "format": "glb"},
        {**TRIANGLE_MESH, "minimum_meshes": 1, "minimum_primitives": 1},
    ]
    assert evaluate(assertions, _glb_output(_glb())) == {}


def _lines_mesh() -> dict[str, Any]:
    primitive = {"attributes": {"POSITION": 0}, "indices": 1, "mode": 1}
    return {"meshes": [{"primitives": [primitive]}]}


def _vec2_position() -> dict[str, Any]:
    accessor = {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC2"}
    index = {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
    return {"accessors": [accessor, index]}


@pytest.mark.parametrize(
    ("content", "assertion"),
    [
        pytest.param(_glb(), {**TRIANGLE_MESH, "minimum_primitives": 2}, id="few"),
        pytest.param(_glb(), {**TRIANGLE_MESH, "minimum_meshes": 2}, id="few-meshes"),
        pytest.param(_glb(), {**TRIANGLE_MESH, "profile": "voxel"}, id="profile"),
        pytest.param(_glb(meshes=[]), TRIANGLE_MESH, id="no-meshes"),
        pytest.param(_glb(**_lines_mesh()), TRIANGLE_MESH, id="lines"),
        pytest.param(_glb(**_vec2_position()), TRIANGLE_MESH, id="vec2-position"),
        pytest.param(_glb(asset={"version": "1.0"}), TRIANGLE_MESH, id="gltf-1"),
        pytest.param(_glb()[:-4], TRIANGLE_MESH, id="truncated"),
        pytest.param(b"glTF" + b"\0" * 40, TRIANGLE_MESH, id="not-glb"),
    ],
)
def test_a_glb_without_the_declared_triangle_meshes_fails(
    content: bytes, assertion: dict[str, Any]
) -> None:
    with pytest.raises(AssertionFailed) as missed:
        evaluate([assertion], _glb_output(content))
    assert missed.value.kind == "glb-structure"


def test_an_accessor_beyond_its_buffer_view_fails() -> None:
    index = {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}
    accessors = [_vec2_position()["accessors"][0] | {"type": "VEC3"}, index]
    with pytest.raises(AssertionFailed, match="exceeds its bufferView"):
        evaluate([TRIANGLE_MESH], _glb_output(_glb(accessors=accessors)))


TEXTURED = {"kind": "glb-structure", "profile": "textured"}


def test_a_textured_glb_with_material_texture_and_uv_holds() -> None:
    assert evaluate([TEXTURED], _glb_output(_glb(textured=True))) == {}


@pytest.mark.parametrize(
    "overrides",
    [
        {"materials": []},
        {"materials": [{}]},
        {"textures": []},
        {"textures": [{"source": 9}]},
        {"images": []},
        {"images": [{"bufferView": 9, "mimeType": "image/png"}]},
        {"images": [{"bufferView": 3, "mimeType": "text/plain"}]},
        {"images": [{"uri": "missing.png"}]},
        {"meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}]},
        {
            "meshes": [
                {
                    "primitives": [
                        {
                            "attributes": {"POSITION": 0, "TEXCOORD_0": 0},
                            "indices": 1,
                            "material": 0,
                        }
                    ]
                }
            ]
        },
    ],
)
def test_a_textured_glb_requires_bound_materials_textures_and_uv(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(AssertionFailed) as missed:
        evaluate([TEXTURED], _glb_output(_glb(textured=True, **overrides)))
    assert missed.value.kind == "glb-structure"


@pytest.mark.parametrize("content", [_glb(), _glb(textured=True)[:-4]])
def test_textured_profile_rejects_bare_mesh_and_invalid_binary(content: bytes) -> None:
    with pytest.raises(AssertionFailed):
        evaluate([TEXTURED], _glb_output(content))


TEXTURED_PBR = {"kind": "glb-structure", "profile": "textured-pbr"}


def _pbr_glb() -> bytes:
    return _glb(
        textured=True,
        materials=[
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                }
            }
        ],
        textures=[{"source": 0}, {"source": 1}],
        images=[
            {"bufferView": 3, "mimeType": "image/png"},
            {"bufferView": 3, "mimeType": "image/png"},
        ],
    )


def test_textured_pbr_checks_both_material_channels() -> None:
    assert evaluate([TEXTURED_PBR], _glb_output(_pbr_glb())) == {}
    with pytest.raises(AssertionFailed, match="metallicRoughnessTexture"):
        evaluate([TEXTURED_PBR], _glb_output(_glb(textured=True)))


@pytest.mark.parametrize(
    "info", [{"index": 9}, {"index": 0}, {"index": 1, "texCoord": 1}]
)
def test_textured_pbr_rejects_invalid_or_shared_metallic_roughness(
    info: dict[str, Any],
) -> None:
    content = _glb(
        textured=True,
        materials=[
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": info,
                }
            }
        ],
        textures=[{"source": 0}, {"source": 0}],
    )
    with pytest.raises(AssertionFailed):
        evaluate([TEXTURED_PBR], _glb_output(content))


SKINNED = {"kind": "glb-structure", "profile": "skinned"}


def test_a_skinned_glb_with_a_bound_skin_and_vertex_weights_holds() -> None:
    """Catches the sweep failing SkinTokens' rigged output as an unchecked profile."""
    assert evaluate([SKINNED], _glb_output(_glb(skinned=True))) == {}


def _skinned_attributes(**attributes: int) -> dict[str, Any]:
    primitive = {"attributes": {"POSITION": 0, **attributes}, "indices": 1}
    return {"meshes": [{"primitives": [primitive]}]}


def _skinned_accessors(joint_count: int) -> dict[str, Any]:
    position = {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}
    index = {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"}
    joints = {"bufferView": 2, "componentType": 5121, "type": "VEC4"}
    weights = {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC4"}
    return {"accessors": [position, index, joints | {"count": joint_count}, weights]}


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"skins": []}, id="no-skin"),
        pytest.param({"skins": [{"joints": []}]}, id="no-joints"),
        pytest.param({"skins": [{"joints": [9]}]}, id="unknown-joint"),
        pytest.param({"skins": [{"joints": [1, 1]}]}, id="duplicate-joints"),
        pytest.param({"nodes": [{"mesh": 0}, {}]}, id="unbound-mesh"),
        pytest.param({"nodes": [{}, {}]}, id="no-mesh-node"),
        pytest.param(_skinned_attributes(WEIGHTS_0=3), id="no-joints-attribute"),
        pytest.param(_skinned_attributes(JOINTS_0=2), id="no-weights-attribute"),
        pytest.param(
            _skinned_attributes(JOINTS_0=3, WEIGHTS_0=3), id="float-joints-attribute"
        ),
        pytest.param(
            _skinned_attributes(JOINTS_0=2, WEIGHTS_0=2), id="byte-weights-attribute"
        ),
        pytest.param(_skinned_accessors(2), id="joints-count"),
    ],
)
def test_a_skinned_glb_requires_a_bound_skin_with_joints_and_vertex_weights(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(AssertionFailed) as missed:
        evaluate([SKINNED], _glb_output(_glb(skinned=True, **overrides)))
    assert missed.value.kind == "glb-structure"


def test_skintokens_mesh_only_input_is_a_mesh_but_not_skinned() -> None:
    """The job's input fixture has no rig: only the job's output can pass ``skinned``."""
    fixtures = ROOT / "qualification/fixtures"
    content = (fixtures / "skintokens-rigged-figure.glb").read_bytes()
    assert evaluate([TRIANGLE_MESH], _glb_output(content)) == {}
    with pytest.raises(AssertionFailed, match="skins"):
        evaluate([SKINNED], _glb_output(content))


#: A GLB that holds for each contract profile; a new profile needs one, and a checker.
PROFILE_EXAMPLES = {
    QualificationGlbProfile.TRIANGLE_MESH: _glb(),
    QualificationGlbProfile.TEXTURED: _glb(textured=True),
    QualificationGlbProfile.TEXTURED_PBR: _pbr_glb(),
    QualificationGlbProfile.SKINNED: _glb(skinned=True),
}


@pytest.mark.parametrize("profile", list(QualificationGlbProfile))
def test_the_sweep_checks_every_glb_profile_the_contract_allows(
    profile: QualificationGlbProfile,
) -> None:
    """Catches a contract profile the sweep fails as unchecked (SkinTokens' ``skinned``)."""
    assert profile in job_media.GLB_PROFILE_CHECKS
    assertion = {"kind": "glb-structure", "profile": profile.value}
    assert evaluate([assertion], _glb_output(PROFILE_EXAMPLES[profile])) == {}


#: The adapters' (and platform's) validator calls the triangle-mesh profile geometry.
VALIDATOR_PROFILES = {QualificationGlbProfile.TRIANGLE_MESH: "geometry"}


@pytest.mark.parametrize("profile", list(QualificationGlbProfile))
def test_the_sweep_accepts_what_the_adapter_validator_publishes(
    profile: QualificationGlbProfile, tmp_path: Path
) -> None:
    """Catches the sweep failing a GLB the job's own validator let it publish."""
    validator_profile = VALIDATOR_PROFILES.get(profile, profile.value)
    builder = Glb()
    content = builder.bytes(builder.document(validator_profile))
    output = tmp_path / "output.glb"
    output.write_bytes(content)
    validator = load_validator(CONTEXTS[0])
    validator.validate_mesh_glb(output, profile=validator_profile)  # pyright: ignore[reportAttributeAccessIssue]
    assertion = {"kind": "glb-structure", "profile": profile.value}
    assert evaluate([assertion], _glb_output(content)) == {}


@pytest.mark.parametrize("fallback", [False, True])
def test_pixal3d_webp_export_passes_the_sweep(fallback: bool) -> None:
    """Catches the sweep rejecting the adapter's required WebP texture sources."""
    content = (FIXTURES / "pixal3d-trimesh-4.10.1-padded.glb").read_bytes()
    document, blob = job_media._glb_chunks(content)
    if fallback:
        document["images"].append({"bufferView": 2, "mimeType": "image/png"})
        for texture in document["textures"]:
            texture["source"] = 2
    evaluate([TEXTURED_PBR], _glb_output(_repack_glb(document, blob)))


def _repack_glb(document: dict[str, Any], blob: bytes) -> bytes:
    text = json.dumps(document).encode()
    text += b" " * (-len(text) % 4)
    body = struct.pack("<II", len(text), 0x4E4F534A) + text
    body += struct.pack("<II", len(blob), 0x004E4942) + blob
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


@pytest.mark.parametrize(
    "damage",
    ["used", "required", "index", "mime", "uri", "shared", "extension", "core"],
)
def test_sweep_rejects_broken_webp_texture_references(damage: str) -> None:
    """Extension support must preserve declaration, source and distinct-image checks."""
    content = (FIXTURES / "pixal3d-trimesh-4.10.1-padded.glb").read_bytes()
    document, blob = job_media._glb_chunks(content)
    if damage == "used":
        document["extensionsUsed"] = []
    elif damage == "required":
        document["extensionsRequired"] = []
    elif damage == "index":
        document["textures"][0]["extensions"]["EXT_texture_webp"]["source"] = 9
    elif damage == "mime":
        document["images"][0]["mimeType"] = "image/png"
    elif damage == "uri":
        document["images"][0]["uri"] = "external.webp"
    elif damage == "shared":
        document["textures"][1]["extensions"]["EXT_texture_webp"]["source"] = 0
    elif damage == "extension":
        document["textures"][0]["extensions"]["EXT_texture_webp"] = None
    elif damage == "core":
        document["textures"][0]["source"] = 9
    with pytest.raises(AssertionFailed):
        evaluate([TEXTURED_PBR], _glb_output(_repack_glb(document, blob)))


# -- realtime-transcript -----------------------------------------------------------------
REVISION = "06b067617677661194cf837970fe3a10f1a0e56d"


TRANSCRIPT = {
    "kind": "realtime-transcript",
    "media_type": "application/x-ndjson",
    "model_revision": REVISION,
}


def _record(record_type: str, **fields: Any) -> dict[str, Any]:
    return {"type": record_type, "elapsed_seconds": 0.5, **fields}


def _frame(index: int) -> dict[str, Any]:
    return _record(
        "frame-ack", event_index=index, timestamp=float(index), dropped_oldest=False
    )


def _transcript(*records: dict[str, Any]) -> list[Output]:
    lines = [
        json.dumps({"sequence": sequence, **record})
        for sequence, record in enumerate(records)
    ]
    content = ("\n".join(lines) + "\n").encode()
    return [Output("transcript.jsonl", "application/x-ndjson", content)]


START = _record("session-start", model_revision=REVISION)


STOP = _record("session-stop")


TEXT = _record("output", kind="text", text="a red square")


def test_a_realtime_transcript_in_order_holds() -> None:
    assert evaluate([TRANSCRIPT], _transcript(START, _frame(0), TEXT, STOP)) == {}
    two_frames = _transcript(START, _frame(0), _frame(1), STOP, TEXT)
    assert evaluate([{**TRANSCRIPT, "frame_count": 2}], two_frames) == {}


@pytest.mark.parametrize(
    ("outputs", "assertion"),
    [
        pytest.param(
            _transcript(START, _frame(0), STOP),
            {**TRANSCRIPT, "model_revision": "0" * 40},
            id="other-revision",
        ),
        pytest.param(
            _transcript(START, _frame(0), STOP),
            {**TRANSCRIPT, "frame_count": 2},
            id="frames-missing",
        ),
        pytest.param(
            _transcript(START, STOP, _frame(0)), TRANSCRIPT, id="stop-before-frame"
        ),
        pytest.param(
            _transcript(START, _frame(0), STOP, STOP), TRANSCRIPT, id="two-stops"
        ),
        pytest.param(_transcript(START, _frame(1), STOP), TRANSCRIPT, id="frame-index"),
        pytest.param(
            _transcript(START, _frame(0), _record("output", kind="x", text=""), STOP),
            TRANSCRIPT,
            id="output-kind",
        ),
        pytest.param(
            _transcript(START, _frame(0) | {"extra": 1}, STOP),
            TRANSCRIPT,
            id="record-shape",
        ),
        pytest.param(
            _transcript(START | {"elapsed_seconds": 1.0}, _frame(0), STOP),
            TRANSCRIPT,
            id="elapsed-backwards",
        ),
        pytest.param(_transcript(START, STOP), TRANSCRIPT, id="too-short"),
    ],
)
def test_a_realtime_transcript_out_of_contract_fails(
    outputs: list[Output], assertion: dict[str, Any]
) -> None:
    with pytest.raises(AssertionFailed) as missed:
        evaluate([assertion], outputs)
    assert missed.value.kind == "realtime-transcript"


def test_a_transcript_record_with_a_duplicate_key_fails() -> None:
    lines = [json.dumps({"sequence": 0, **START})]
    lines.append('{"sequence": 1, "sequence": 1, "type": "session-stop"}')
    lines.append(json.dumps({"sequence": 2, **TEXT}))
    outputs = [Output("t.jsonl", "application/x-ndjson", "\n".join(lines).encode())]
    with pytest.raises(AssertionFailed):
        evaluate([TRANSCRIPT], outputs)


# -- video-metadata ----------------------------------------------------------------------
VIDEO = {
    "kind": "video-metadata",
    "media_type": "video/mp4",
    "width": 64,
    "height": 48,
    "fps": 24,
    "fps_tolerance": 0.01,
    "frame_count": 24,
    "codec": "h264",
    "pixel_format": "yuv420p",
    "stream_count": 1,
    "audio_streams": 0,
    "minimum_duration_seconds": 0.99,
    "maximum_duration_seconds": 1.01,
}


WITH_AUDIO = {
    **VIDEO,
    "stream_count": 2,
    "audio_streams": 1,
    "audio_codec": "aac",
    "audio_channels": 1,
    "audio_sample_rate": 48000,
    "minimum_audio_duration_seconds": 0.9,
    "maximum_audio_duration_seconds": 1.1,
    "maximum_av_sync_delta_seconds": 0.1,
    "minimum_container_duration_seconds": 0.9,
    "maximum_container_duration_seconds": 1.1,
}


def _mp4(tmp_path: Path, *, audio: bool = False) -> list[Output]:
    """A one-second 64x48 H.264 MP4 at 24 fps, made here; skipped without ffmpeg/x264."""
    if shutil.which("ffmpeg") is None or job_media.ffprobe() is None:
        pytest.skip("ffmpeg and ffprobe are not installed on this host")
    path = tmp_path / "out.mp4"
    argv = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=24"]
    if audio:
        argv += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000"]
        argv += ["-c:a", "aac", "-ac", "1", "-t", "1"]
    argv += ["-frames:v", "24", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    if subprocess.run(argv, capture_output=True, check=False).returncode != 0:
        pytest.skip("this host's ffmpeg cannot encode H.264 (libx264)")
    return [Output("out.mp4", "video/mp4", path.read_bytes())]


def test_a_video_whose_metadata_matches_holds(tmp_path: Path) -> None:
    assert evaluate([VIDEO], _mp4(tmp_path)) == {}


def test_a_video_with_its_audio_track_holds(tmp_path: Path) -> None:
    assert evaluate([WITH_AUDIO], _mp4(tmp_path, audio=True)) == {}


@pytest.mark.parametrize(
    "change",
    [
        {"width": 65},
        {"frame_count": 25},
        {"fps": 25},
        {"codec": "hevc"},
        {"audio_streams": 1},
        {"minimum_duration_seconds": 2.0, "maximum_duration_seconds": 3.0},
    ],
    ids=lambda change: next(iter(change)),
)
def test_a_video_whose_metadata_differs_fails(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    with pytest.raises(AssertionFailed) as missed:
        evaluate([{**VIDEO, **change}], _mp4(tmp_path))
    assert missed.value.kind == "video-metadata"


def test_a_video_with_audio_out_of_sync_or_rate_fails(tmp_path: Path) -> None:
    outputs = _mp4(tmp_path, audio=True)
    for change in ({"audio_sample_rate": 44100}, {"audio_channels": 2}):
        with pytest.raises(AssertionFailed):
            evaluate([{**WITH_AUDIO, **change}], outputs)


def test_bytes_ffprobe_cannot_read_fail(tmp_path: Path) -> None:
    if job_media.ffprobe() is None:
        pytest.skip("ffprobe is not installed on this host")
    with pytest.raises(AssertionFailed, match="ffprobe rejected"):
        evaluate([VIDEO], [Output("out.mp4", "video/mp4", b"not a video")])


MP4_STUB = [Output("out.mp4", "video/mp4", b"\0\0\0\x18ftypisom moov")]


def test_without_ffprobe_a_video_is_not_evaluated_never_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(job_media.shutil, "which", lambda name: None)
    assertions = [{"kind": "file-count", "exact": 1}, VIDEO]
    assert evaluate(assertions, MP4_STUB) == {"video-metadata": "ffprobe-missing"}
    # What is decidable without ffprobe still fails: no MP4 selected at all.
    png = [Output("a.png", "image/png", b"\x89PNG")]
    with pytest.raises(AssertionFailed, match="selected no output"):
        evaluate([VIDEO], png)


def test_an_ffprobe_that_cannot_run_is_not_evaluated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(*args: Any, **kwargs: Any) -> Any:
        raise subprocess.TimeoutExpired("ffprobe", 30)

    monkeypatch.setattr(job_media.shutil, "which", lambda name: "/usr/bin/ffprobe")
    monkeypatch.setattr(job_media.subprocess, "run", timeout)
    assert evaluate([VIDEO], MP4_STUB) == {"video-metadata": "ffprobe-failed"}


# ----------------------------------------------------------------------------
# Job recipes are always tested; an older platform-skip entry returns to pending.


def _rows(tmp_path: Path, key: str) -> list[dict[str, Any]]:
    path = tmp_path / "results.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if r.get("recipe") == key]


def test_job_recipe_is_pending_without_any_flag(tmp_path: Path) -> None:
    job = FakeRecipe("ocr", adapter="artifact-job")
    sweep, _, _ = make_sweep(tmp_path, [job], [FakeModel("m1")])
    sweep.refresh_catalog()
    assert sweep.state.status(job.key) == "pending"
    assert [r.key for r in sweep.pending()] == [job.key]


def test_an_older_platform_skip_returns_to_pending(tmp_path: Path) -> None:
    job = FakeRecipe("ocr", adapter="artifact-job")
    sweep, _, _ = make_sweep(tmp_path, [job], [FakeModel("m1")])
    sweep.refresh_catalog()
    sweep.state.recipes[job.key].update(
        status="skipped",
        reason="job recipes are not loadable through a fleet profile on this platform yet",
        reason_kind=PLATFORM_SKIP,
    )
    sweep.refresh_catalog()
    entry = sweep.state.recipes[job.key]
    assert entry["status"] == "pending"
    assert "reason" not in entry
    assert "reason_kind" not in entry
    assert [r.key for r in sweep.pending()] == [job.key]


def test_job_recipe_in_a_live_lane_is_left_to_finish(tmp_path: Path) -> None:
    job = FakeRecipe("ocr", adapter="artifact-job")
    sweep, _, clock = make_sweep(tmp_path, [job], [FakeModel("m1")])
    sweep.state.slots[job.key] = {
        "request_key": "lane-request",
        "phase": "loading",
        "alias": "ocr",
        "node_ids": ["spk_a"],
        "started_at": clock.now() + 1,
    }
    sweep.refresh_catalog()
    assert sweep.state.status(job.key) == "pending"
    assert job.key not in [r.key for r in sweep.pending()]


def test_a_job_recipe_passes_through_one_artifact_job(tmp_path: Path) -> None:
    job = FakeRecipe("ocr", adapter="artifact-job")
    sweep, fleet, _ = make_sweep(tmp_path, [job], [FakeModel("m1")])
    assert sweep.run() == 0
    assert sweep.state.status(job.key) == "passed"
    assert [step for step, _ in fleet.job_calls] == ["create", "submit", "download"]
    (row,) = [r for r in _rows(tmp_path, job.key) if r["status"] == "passed"]
    (case,) = row["result"]["cases"]
    assert row["result"]["kind"] == "job"
    assert case["outputs"][0]["name"] == "out.png"
    assert "not_evaluated" not in case


def test_three_identical_untyped_job_create_replies_defer_and_the_next_recipe_runs(
    tmp_path: Path,
) -> None:
    """vonkctl's generic ``control.api_error`` carries no typed wait: it is bounded, not endless."""
    bad = FakeRecipe("bad", adapter="artifact-job")
    good = FakeRecipe("good", adapter="artifact-job")
    sweep, fleet, _ = make_sweep(tmp_path, [bad, good], [FakeModel("m1")])
    detail = (
        "document does not match the canonical ArtifactJobCreate contract: "
        "$.timeout_seconds: violates maximum"
    )
    envelope = fleet._error("control.api_error", detail)[1]
    schema = FIXTURES / "vonkctl-error-v2.schema.json"
    jsonschema.Draft202012Validator(json.loads(schema.read_text())).validate(
        {**envelope, "schema_version": 2}
    )
    real = fleet._recipe_job

    def refuse_bad(a: list[str]) -> tuple[int, Any]:
        if a[0] == "create":
            run_id = a[a.index("--run") + 1]
            if any(r["run_id"] == run_id and r["alias"] == "bad" for r in fleet.runs):
                return fleet._error("control.api_error", detail)
        return real(a)

    fleet._recipe_job = refuse_bad
    for _ in range(8):
        if sweep.run() == 0 and sweep.state.status(good.key) == "passed":
            break
    assert sweep.state.status(good.key) == "passed"
    deferred = [
        r
        for r in _rows(tmp_path, bad.key)
        if r.get("evidence", {}).get("identical_exits") == IDENTICAL_EXIT_LIMIT
    ]
    assert len(deferred) == 1
    assert deferred[0]["disposition"] == "fail"
    assert sweep.state.status(bad.key) == "deferred"
