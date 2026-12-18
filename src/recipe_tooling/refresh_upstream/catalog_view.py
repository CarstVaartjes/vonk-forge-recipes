"""The catalog adapters the refresh reads."""

from __future__ import annotations

import json
import posixpath
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from recipe_tooling import vendored_upstream as vendored
from recipe_tooling.kit_pins import check as kit_check
from recipe_tooling.kit_pins import consumers as kit_consumers
from recipe_tooling.kit_pins import declarations as kit_declarations
from recipe_tooling.kit_pins import model as kit_model
from recipe_tooling.qualification.recipe_source import (
    models_by_slug,
    read_recipe_document,
)
from recipe_tooling.refresh_upstream import model as refresh_model
from recipe_tooling.upstream_drift import inventory as drift_inventory
from recipe_tooling.upstream_drift import model as drift_model
from recipe_tooling.vendored_manifest import VendoredManifest


@dataclass(slots=True)
class Catalog:
    root: Path
    recipes: dict[str, dict[str, Any]] = field(default_factory=dict)  # id -> document
    models: dict[str, dict[str, Any]] = field(default_factory=dict)  # slug -> document

    @classmethod
    def load(cls, root: Path) -> Catalog:
        catalog_ = cls(root)
        catalog_.models = models_by_slug(root / "models")
        for path in sorted((root / "recipes").glob("*.json")):
            document = read_recipe_document(path, catalog_.models.get)
            catalog_.recipes[document["identity"]["slug"]] = document
        return catalog_

    def recipe_path(self, recipe_id: str) -> Path:
        return self.root / "recipes" / f"{recipe_id}.json"

    def model_path(self, slug: str) -> Path:
        return self.root / "models" / f"{slug}.json"

    def model_references(self, slug: str) -> list[str]:
        return [
            recipe_id
            for recipe_id, document in self.recipes.items()
            if any(m["model"]["slug"] == slug for m in document["models"])
        ]

    def catalogued(self, repo: str, revision: str) -> dict[str, Any] | None:
        for document in self.models.values():
            source = document.get("source") or {}
            if (
                source.get("revision") == revision
                and source.get("repository", "").lower()
                == f"https://huggingface.co/{repo}".lower()
            ):
                return document
        return None


@dataclass(frozen=True, slots=True)
class AdapterPin:
    repo: str
    commit: str
    directory: Path
    derived: bool = False  # the commit is locked from what the recipe's kit declares


def adapter_manifest(directory: Path) -> dict[str, Any]:
    path = directory / vendored.MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def kit_directory(root: Path, recipe: dict[str, Any]) -> Path | None:
    """The adapter directory when its manifest declares kit dependencies.

    Decided by the manifest alone, as ``kit-pins check`` does: an adapter may build from
    a named Dockerfile (``execution.build.dockerfile``), not only ``Dockerfile``.
    """
    directory = root / recipe["execution"]["build"]["context"]["path"]
    return directory if "kit" in adapter_manifest(directory) else None


def declares_adapter_source(directory: Path | None) -> bool:
    """Whether the kit declares what the adapter's source pin would only duplicate.

    A declared base (the engine the kit's patches apply to) or image (what the Dockerfile's
    labels name the source of) is derived from the kit, so the adapter's own pin is not a
    second thing to follow. A kit that declares only models leaves the adapter pin alone.
    """
    if directory is None:
        return False
    try:
        wanted = kit_declarations.declarations(adapter_manifest(directory))
    except kit_model.KitError:
        return False  # reported by check_kit_dependencies
    return any(
        d.datasource == "oci-image" or kit_check.declares_base([d]) for d in wanted
    )


def image_label_claim(directory: Path | None, pin: AdapterPin | None) -> bool:
    """Whether the adapter's pin is only a label about the image it runs ``FROM``.

    An adapter with no ``vendored-upstream.json`` takes its pin from the
    Dockerfile's ``org.opencontainers.image.source`` / ``.revision`` labels. When the
    Dockerfile builds ``FROM`` a digest-pinned image of that repository (its name is in
    the image's) and never uses the repository (``adapter_usage``: no clone, archive, URL or
    commit-named file; labels and a NOTICE only cite it), the label is a claim about what the image is built
    from, not a git pin the refresh may advance: the upstream repository's newest release
    is not what the digest contains. The refresh never moves such a label; it is
    corrected only by a change that also states what the image records.
    """
    if directory is None or pin is None or adapter_manifest(directory):
        return (
            False  # a manifest declares a source, a kit or vendored files: a real pin
        )
    dockerfile = directory / "Dockerfile"
    name = pin.repo.rsplit("/", 1)[-1].lower()
    pinned = any(
        digest and name in image.lower()
        for image, _, digest in (
            kit_consumers.split_image(match["image"])
            for match in kit_consumers.FROM_LINE.finditer(
                dockerfile.read_text(encoding="utf-8")
            )
        )
    )
    return pinned and adapter_usage(directory, pin.repo, pin.commit) == (set(), False)


def whole_kit(directory: Path | None) -> bool:
    """Whether every changed file of the kit repository is judged (the default).

    A kit that is one directory of a creator's monorepo sets ``"whole": false``: only its
    declarations are checked, and the repository's other changes are judged as for any
    source.
    """
    return directory is not None and adapter_manifest(directory)["kit"].get(
        "whole", True
    )


def judges_whole_kit(
    cited: tuple[str, ...] | None, *, owns_adapter: bool, declared_whole: bool | None
) -> bool:
    """Whether every changed file of the kit repository is judged, not a cited subdirectory.

    ``cited`` is ``kit_citation_scope``; ``declared_whole`` the manifest's ``kit.whole``
    (None: no declared kit, where a citation of the whole repository decides). A citation
    naming a subdirectory scopes the kit to it, and an adapter that owns the repository
    is not a kit of it.
    """
    if cited or owns_adapter:
        return False
    return cited is not None if declared_whole is None else declared_whole


def adapter_pin(root: Path, recipe: dict[str, Any]) -> AdapterPin | None:
    directory = root / recipe["execution"]["build"]["context"]["path"]
    manifest = adapter_manifest(directory)
    try:
        found = vendored._source(directory, VendoredManifest.model_validate(manifest))
    except (KeyError, OSError, ValueError):
        return None
    if found is None:
        return None
    return AdapterPin(found[0], found[1], directory, "kit" in manifest)


def kit_citation(repo: str) -> re.Pattern[str]:
    return re.compile(
        rf"(github\.com/{re.escape(repo)}/tree/)([0-9a-f]{{40}})", re.IGNORECASE
    )


def kit_citation_scope(directory: Path | None, repo: str) -> tuple[str, ...] | None:
    """Where the adapter's files cite the repository as their source; None when they do not.

    An adapter that records ``github.com/<repo>/tree/<commit>`` (a recipe-patches source
    label, a NOTICE) was built from the repository: its patches and scripts are that
    repository's, so the repository is a kit, not a model card. A citation that names a
    subdirectory (``tree/<commit>/models/vllm-sr``) makes only that subdirectory the kit;
    the empty tuple means the whole repository.
    """
    if directory is None or not directory.is_dir():
        return None
    needle = re.compile(
        kit_citation(repo).pattern + r"(/[^\s)\"'`<>]*)?", re.IGNORECASE
    )
    found = False
    scopes: set[str] = set()
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 1_000_000:
            continue
        if path.suffix in {".gz", ".zip", ".tar", ".patch", ".diff"}:
            continue
        for match in needle.finditer(
            path.read_text(encoding="utf-8", errors="replace")
        ):
            found = True
            subdirectory = (match.group(3) or "").strip("/").rstrip(".,;:")
            if not subdirectory:
                return ()
            scopes.add(subdirectory)
    return tuple(sorted(scopes)) if found else None


def cites_kit(directory: Path | None, repo: str) -> bool:
    return kit_citation_scope(directory, repo) is not None


def in_scope(path: str, scope: tuple[str, ...]) -> bool:
    """Whether a path lies in one of the kit's subdirectories (all of it when unscoped)."""
    return not scope or any(path == s or path.startswith(s + "/") for s in scope)


def scoped(
    comparison: refresh_model.Comparison,
    scope: tuple[str, ...],
    unchanged: Callable[[str], bool],
) -> refresh_model.Comparison:
    """The comparison restricted to the kit's subdirectories.

    GitHub's file list stops at 300 files (``truncated``); the files of a subdirectory
    may be among those it left out. ``unchanged(directory)`` reads from git trees whether
    a directory differs between the commits only in files nothing runs: when every scope
    directory does not, nothing that matters changed and the scoped comparison is complete.
    Otherwise it stays truncated.
    """
    if not scope:
        return comparison
    files = [
        f
        for f in comparison.files
        if in_scope(f["filename"], scope)
        or in_scope(f.get("previous_filename", ""), scope)
    ]
    truncated = comparison.truncated and not all(unchanged(s) for s in scope)
    return replace(comparison, files=files, truncated=truncated)


def judged_content(
    comparison: refresh_model.Comparison,
    scope: tuple[str, ...],
    mirrored: set[str] | frozenset[str],
    tree: Callable[[str], str | None],
) -> dict[str, str] | None:
    """What a judged (scoped) comparison holds, by content: changed path -> blob at the
    target ("" when removed).

    Docs and what never runs are left out, unless the adapter mirrors them. A list
    GitHub cut, could not make (a rewritten history) or gave without a blob id is no
    content: the scope directories' trees at the target (``tree``) are, and with no
    scope the target itself (None).
    """
    judged = [
        f
        for f in comparison.files
        if refresh_model.runs(f["filename"]) or f["filename"] in mirrored
    ]
    if not (
        comparison.truncated
        or comparison.rewritten
        or any(f.get("status") != "removed" and not f.get("sha") for f in judged)
    ):
        return {
            f["filename"]: "" if f.get("status") == "removed" else str(f["sha"])
            for f in judged
        }
    return {f"{s}/": tree(s) or "" for s in scope} if scope else None


MOD_PATH = re.compile(r"(?<![\w-])(mods/[\w.-]+)")


def active_mods(directory: Path | None) -> set[str]:
    """Upstream mod paths a vendored creator yaml names that the adapter lacks.

    A creator's launcher applies the ``mods/<name>`` directories its recipe file lists
    from the creator's repository (a mod's script may download what the recipe mirrors),
    so they are used even though no URL names them. No yaml is parsed: every
    ``mods/<name>`` token counts, commented ones too, in any list spelling. Over-review
    is harmless.
    """
    found: set[str] = set()
    if directory is None or not directory.is_dir():
        return found
    for path in sorted(directory.rglob("*.y*ml")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for name in MOD_PATH.findall(text):
            if not (directory / name).exists():
                found.add(name)
    return found


def maps_subset(directory: Path | None) -> bool:
    """Whether the adapter takes a mapped subset of the repository (renamed files).

    Its manifest names which upstream paths its vendored copies come from; mentions of
    the repository elsewhere in its files do not make the rest of the repository used.
    """
    if directory is None:
        return False
    manifest = adapter_manifest(directory)
    return bool(manifest.get("renamed") or manifest.get("renamed_dirs"))


def adapter_texts(directory: Path | None, recipe: dict[str, Any]) -> dict[str, str]:
    """What the adapter and its recipe say: every build-context file by relative path
    (archives, wheels and files over 1 MB skipped), and the recipe document under ``""``.

    The one reader for questions of the form "does the adapter name X" (an installed
    library's ``examples/``, an upstream script). Comments count: they may cite what the
    adapter mirrors.
    """
    if directory is None or not directory.is_dir():
        return {}
    texts = {"": json.dumps(recipe)}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 1_000_000:
            continue
        if path.suffix in {".gz", ".zip", ".tar", ".whl"}:
            continue
        texts[path.relative_to(directory).as_posix()] = path.read_text(
            encoding="utf-8", errors="replace"
        )
    return texts


def installs_library(texts: dict[str, str], repo: str) -> bool:
    """Whether the adapter pip-installs the repository as a library.

    By URL (``pip install git+https://github.com/<repo>`` or its ``/archive/``), or the
    way the authoring guide vendors a source: the Dockerfile downloads the repository's
    archive, extracts it into a directory and pip-installs that directory
    (``archive_installs``). Not when the adapter or the recipe names a path under a
    directory an installed library does not run (``refresh_model.LIBRARY_HARMLESS_DIRS``):
    naming one means the adapter runs it from the tree.
    """
    escaped = re.escape(repo)
    install = re.compile(
        rf"\bpip3?\s+install\b[^\n]*(?:git\+https?://github\.com/{escaped}\b"
        rf"|github\.com/{escaped}/archive/)"
        rf"|^\s*git\+https?://github\.com/{escaped}\b",
        re.IGNORECASE | re.MULTILINE,
    )
    installed = any(
        install.search(text.replace("\\\n", " ")) is not None
        or (base == "Dockerfile" and archive_installs(text, repo))
        for name, text in texts.items()
        if (base := PurePosixPath(name).name) == "Dockerfile"
        or base.startswith("requirements")
    )
    return installed and not any(
        LIBRARY_PATH.search(URL.sub("", text)) for text in texts.values()
    )


# A path under a directory an installed library does not run, as a word of its own
# (``/opt/x/examples/run.py``, ``docker/``); a URL is no path (``github.com/example/...``
# names an owner).
LIBRARY_PATH = re.compile(
    r"(?<![\w.-])(?:"
    + "|".join(re.escape(d) for d in sorted(refresh_model.LIBRARY_HARMLESS_DIRS))
    + r")/",
    re.IGNORECASE,
)
URL = re.compile(r"\w+://\S+")
SHELL_SEPARATORS = frozenset({"&&", "||", ";", "|", "&", ";;"})
PIP_VALUE_OPTIONS = frozenset({"-r", "--requirement", "-c", "--constraint"})


def archive_installs(dockerfile: str, repo: str) -> bool:
    """Whether the Dockerfile pip-installs a directory it extracted ``repo``'s archive into.

    The chain, across ``RUN`` instructions: ``curl``/``wget`` of the repository's
    ``codeload.github.com/<repo>/`` or ``github.com/<repo>/archive/`` URL to a file (or
    piped into ``tar``), ``tar -x`` of that file with ``-C <dir>``, and a ``pip install``
    (``python -m pip``, ``uv pip``) naming ``<dir>``: as a path, as ``.`` after ``cd
    <dir>`` or ``WORKDIR <dir>``, or with extras (``<dir>[asr]``). A requirements or
    constraints file inside it installs other packages, not this one. Any other shape is
    not recognised, so the move is judged by every changed file.
    """
    url = re.compile(
        rf"^https?://(?:codeload\.github\.com/{re.escape(repo)}/"
        rf"|github\.com/{re.escape(repo)}/archive/)",
        re.IGNORECASE,
    )
    text = COMMENT_LINE.sub("", dockerfile).replace("\\\n", " ")
    archives: set[str] = set()
    extracted: set[str] = set()
    workdir = "/"
    for line in text.splitlines():
        keyword, _, body = line.strip().partition(" ")
        if keyword.upper() == "WORKDIR":
            workdir = posixpath.join(workdir, body.strip())
            continue
        if keyword.upper() != "RUN":
            continue
        cwd, piped = workdir, False
        for words, separator in shell_commands(body):
            fetched = any(url.match(word) for word in words)
            if fetched:
                output = option_value(words, ("-o", "--output", "-O"))
                if output is not None:
                    archives.add(posixpath.join(cwd, output))
            elif "tar" in words:
                source, target = tar_extraction(words[words.index("tar") + 1 :])
                reads = (
                    piped
                    if source in (None, "-")
                    else posixpath.join(cwd, source) in archives
                )
                if reads and target is not None:
                    extracted.add(posixpath.normpath(posixpath.join(cwd, target)))
            elif words[:1] == ["cd"] and len(words) > 1:
                cwd = posixpath.join(cwd, words[1])
            elif installs_paths(words, cwd) & extracted:
                return True
            piped = fetched and separator == "|"
    return False


def shell_commands(body: str) -> list[tuple[list[str], str]]:
    """The simple commands of one ``RUN`` body with the separator that follows each."""
    lexer = shlex.shlex(body, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    commands: list[tuple[list[str], str]] = []
    words: list[str] = []
    try:
        for token in lexer:
            if token in SHELL_SEPARATORS:
                commands.append((words, token))
                words = []
            else:
                words.append(token)
    except ValueError:  # unbalanced quotes: judged as unrecognised
        return []
    commands.append((words, ""))
    return [(w, s) for w, s in commands if w]


def option_value(words: list[str], names: tuple[str, ...]) -> str | None:
    """The value of the first of ``names`` (``-o file`` or ``--output=file``)."""
    for index, word in enumerate(words):
        if word in names and index + 1 < len(words):
            return words[index + 1]
        for name in names:
            if name.startswith("--") and word.startswith(name + "="):
                return word[len(name) + 1 :]
    return None


def tar_extraction(arguments: list[str]) -> tuple[str | None, str | None]:
    """``(archive file, target directory)`` of a ``tar`` extraction; ``(None, None)``
    for any other ``tar``. ``-xzf <file>`` bundles and the dashless ``xzf <file>`` count."""
    flags = [
        (index, word.lstrip("-"))
        for index, word in enumerate(arguments)
        if (word.startswith("-") and not word.startswith("--"))
        or (index == 0 and "/" not in word)
    ]
    if not any("x" in bundle for _, bundle in flags) and "--extract" not in arguments:
        return None, None
    source = option_value(arguments, ("-f", "--file"))
    for index, bundle in flags:
        if len(bundle) > 1 and bundle.endswith("f") and index + 1 < len(arguments):
            source = arguments[index + 1]
    return source, option_value(arguments, ("-C", "--directory"))


def installs_paths(words: list[str], cwd: str) -> set[str]:
    """The local paths a ``pip install`` command installs, resolved against ``cwd``."""
    names = [posixpath.basename(word) for word in words]
    starts = [i for i, name in enumerate(names) if name in {"pip", "pip3"}]
    if not starts or "install" not in words[starts[0] :]:
        return set()
    arguments = words[words.index("install", starts[0]) + 1 :]
    paths: set[str] = set()
    for index, word in enumerate(arguments):
        if word.startswith("-") or (
            index and arguments[index - 1] in PIP_VALUE_OPTIONS
        ):
            continue
        if word.startswith((".", "/", "$")):
            paths.add(posixpath.normpath(posixpath.join(cwd, word.split("[", 1)[0])))
    return paths


# A word naming a shell script (``download_model.sh``), a script glob, and a make run.
SCRIPT_NAME = re.compile(
    r"(?<![\w.-])([\w.-]+(?:"
    + "|".join(re.escape(s) for s in sorted(refresh_model.SCRIPT_SUFFIXES))
    + r"))(?![\w.-])",
    re.IGNORECASE,
)
SCRIPT_GLOB = re.compile(
    r"\*(?:"
    + "|".join(re.escape(s) for s in sorted(refresh_model.SCRIPT_SUFFIXES))
    + r")\b",
    re.IGNORECASE,
)
RUNS_MAKE = re.compile(r"(?<![\w.$(-])make(?![\w.-])|\$\(MAKE\)")


def unrun_build_files(texts: dict[str, str]) -> Callable[[str], bool]:
    """Whether a changed upstream shell script or Makefile is one the adapter never runs.

    For an adapter that uses the whole repository (a kit's scripts are what its recipe
    mirrors, so they stay judged). A script (``refresh_model.SCRIPT_SUFFIXES``) is run
    when an adapter file or the recipe names it; a Makefile when an adapter file runs
    ``make``. An adapter that names a script it does not carry, or a script glob, runs
    upstream scripts that may call any other: nothing is waived. A comment that names a
    script counts too: an adapter that mirrors a creator script names it. Every other
    blocking file stays blocking (``refresh_model.is_blocking``).
    """
    if not texts:
        return refresh_model.runs_all
    own = {PurePosixPath(name).name for name in texts if name}
    if set(SCRIPT_NAME.findall("\n".join(texts.values()))) - own:
        return refresh_model.runs_all
    return unnamed_build_files(texts)


def unnamed_build_files(texts: dict[str, str]) -> Callable[[str], bool]:
    """Whether a shell script or Makefile is one these texts never name.

    A script is named by its file name (a script glob names every script); a Makefile
    when a text runs ``make``. The kit-moved signal waives exactly these: a kit adapter
    names the kit scripts it mirrors or runs, and a creator's own test, bisect or
    upstreaming scripts beside them are no launch path we carry.
    """
    text = "\n".join(texts.values())
    if SCRIPT_GLOB.search(text):
        return refresh_model.runs_all
    named = set(SCRIPT_NAME.findall(text))
    makes = RUNS_MAKE.search(text) is not None

    def unrun(name: str) -> bool:
        pure = PurePosixPath(name)
        if pure.name.lower() == refresh_model.MAKEFILE:
            return not makes
        return (
            pure.suffix.lower() in refresh_model.SCRIPT_SUFFIXES
            and pure.name not in named
        )

    return unrun


def release_asset_only(directory: Path | None, repo: str) -> bool:
    """Whether the adapter uses ``repo`` only through its published release downloads.

    ``github.com/<repo>/releases/download/`` is the only way it fetches the repository:
    no clone, archive, codeload, raw URL, bare fetch/checkout or file named after a
    commit. The download is in the Dockerfile (what the refresh rewrites and checks).
    What it runs is the release asset, so a move is judged by the release, not by
    source changes. A ``github.com/<repo>/blob/...`` link is a web page, not a fetch.
    """
    if directory is None or not directory.is_dir():
        return False
    escaped = re.escape(repo)
    other = re.compile(
        "|".join(
            (
                *whole_repo_patterns(escaped)[:-1],
                rf"raw\.githubusercontent\.com/{escaped}/",
                rf"github\.com/{escaped}/raw/",
            )
        ),
        re.IGNORECASE,
    )
    mention = re.compile(rf"github\.com/{escaped}", re.IGNORECASE)
    download = re.compile(rf"github\.com/{escaped}/releases/download/", re.IGNORECASE)
    downloads = False
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if re.search(r"[0-9a-f]{12,}", path.name):
            return False
        if path.stat().st_size > 1_000_000 or path.suffix in {".gz", ".zip", ".tar"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if other.search(text) or (
            mention.search(text) and re.search(WEAK_WHOLE_REPO, text)
        ):
            return False
        if download.search(text):
            # Only the Dockerfile's download is moved and verified by the refresh.
            if path.name != "Dockerfile" or path.parent != directory:
                return False
            downloads = True
    return downloads


def adapter_files(directory: Path) -> set[str]:
    """Relative paths of the adapter's files that could be copies of upstream files."""
    own = {"Dockerfile", vendored.MANIFEST, vendored.KIT_LOCK}
    return {
        path.relative_to(directory).as_posix()
        for path in directory.rglob("*")
        if path.is_file() and path.relative_to(directory).as_posix() not in own
    }


RANK_KEY_MARKERS = ("TF_RANK_SECRET_FILE", "--rank-secret")


def passes_rank_key(context: Path) -> bool:
    """Whether the adapter's launcher passes TensorFold's shared rank key.

    TensorFold 1.3.8 and later refuse a multi-host group without one. The sources are
    the top-level files of the build context except ``vendored-upstream.json``; the
    one predicate for the refresh rule and the launcher guard test.
    """
    return any(
        marker in path.read_text(errors="ignore")
        for path in context.iterdir()
        if path.is_file() and path.name != vendored.MANIFEST
        for marker in RANK_KEY_MARKERS
    )


# TensorFold 1.4.5 and later refuse to serve a non-loopback --host without an API key.
LOOPBACK_ONLY_SINCE = (1, 4, 5)
LOOPBACK_MARKERS = ("tensorfold-loopback", "TENSORFOLD_API_KEY", "--api-key")


def passes_loopback_bind(context: Path) -> bool:
    """Whether the adapter's launcher serves TensorFold on loopback or with a key.

    The sources are the launchers: the top-level files of the build context except
    ``vendored-upstream.json``, the Dockerfile and the shared ``tensorfold-loopback``
    itself (which names the markers whether or not a launcher runs it); the one
    predicate for the refresh rule and the launcher guard test.
    """
    skipped = {vendored.MANIFEST, "Dockerfile", "tensorfold-loopback"}
    return any(
        marker in path.read_text(errors="ignore")
        for path in context.iterdir()
        if path.is_file() and path.name not in skipped
        for marker in LOOPBACK_MARKERS
    )


def refuses_open_bind(repo: str, version: str | None) -> bool:
    """Whether release ``version`` of the GitHub ``repo`` is a TensorFold that refuses an unkeyed open bind."""
    if repo.rsplit("/", 1)[-1].lower() != "tensorfold":
        return False
    parts = (version or "").split(".")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        return False
    return tuple(int(part) for part in parts) >= LOOPBACK_ONLY_SINCE


def source_pin(recipe: dict[str, Any]) -> tuple[str, str, str] | None:
    """(provider, repository, commit) of ``provenance.source_reference``."""
    reference = recipe.get("provenance", {}).get("source_reference")
    if not isinstance(reference, str):
        return None
    try:
        location = drift_inventory.parse_source(reference)
    except drift_model.DriftInputError:
        return None
    if location.embedded_revision is None or location.provider not in {
        "github",
        "huggingface",
    }:
        return None
    return location.provider, location.repository, location.embedded_revision


def github_repositories(catalog_: Catalog) -> set[str]:
    """Every GitHub repository whose newest release or head a run resolves.

    The recipes' sources and adapter pins: what the run prefetches in GraphQL batches.
    Only an optimisation: a recipe whose pins cannot be read here is skipped (its own
    assessment reports it), and a repository left out is asked alone on first use.
    """
    found: set[str] = set()
    for recipe in catalog_.recipes.values():
        try:
            source = source_pin(recipe)
            pin = adapter_pin(catalog_.root, recipe)
        except (KeyError, TypeError, ValueError, OSError, AttributeError):
            continue
        if source is not None and source[0] == "github":
            found.add(source[1])
        if pin is not None:
            found.add(pin.repo)
    return found


# Everything that makes an adapter depend on the whole upstream repository rather than on
# the individual files it vendors or fetches by URL.
WEAK_WHOLE_REPO = (
    r"git\s+(fetch|checkout)\b"  # names no repository: a mention elsewhere
)
# A comment line cites; it fetches nothing.
COMMENT_LINE = re.compile(r"^[ \t]*#.*$", re.MULTILINE)


def whole_repo_patterns(escaped: str) -> tuple[str, ...]:
    """Ways of fetching one repository whole; each names that repository's own URL.

    A Dockerfile that labels the creator's repository and downloads another repository's
    tarball (TensorFold, ComfyUI) uses the creator's repository only where it says so.
    """
    return (
        rf"git\s+clone\b[^\n]*github\.com[/:]{escaped}\b",
        rf"git\+https?://github\.com/{escaped}\b",
        rf"github\.com/{escaped}/archive/",
        rf"codeload\.github\.com/{escaped}/",
        rf"github\.com/{escaped}/releases/download/",
    )


def adapter_usage(
    directory: Path | None, repo: str, commit: str
) -> tuple[set[str], bool]:
    """``(paths named by URL, whole repository used)`` for one upstream repository.

    Vendored files are verified byte for byte by ``check-vendored-upstream``; this adds
    the files an adapter fetches by explicit ``raw.githubusercontent.com`` /
    ``github.com/.../blob|raw/`` URL. An adapter that clones the repository, installs an
    archive of it, or carries a file named after the pinned commit uses all of it. The
    OCI ``image.source`` label and comment lines only cite the repository, so they are
    no mention: a git fetch/checkout of another repository beside them uses nothing of
    this one. (A file a comment names by URL is still a named file.)
    """
    if directory is None or not directory.is_dir():
        return set(), False
    escaped = re.escape(repo)
    urls = re.compile(
        rf"(?:raw\.githubusercontent\.com/{escaped}/[^/\s\"'`)]+/"
        rf"|github\.com/{escaped}/(?:blob|raw)/[^/\s\"'`)]+/)([^\s\"'`)\\?#]+)",
        re.IGNORECASE,
    )
    mentions = re.compile(rf"github\.com/{escaped}", re.IGNORECASE)
    label = re.compile(
        rf"org\.opencontainers\.image\.source=\"?https://github\.com/{escaped}\b",
        re.IGNORECASE,
    )
    paths: set[str] = set()
    whole = weak = False
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if commit[:12] in path.name:
            whole = True
        if path.stat().st_size > 1_000_000 or path.suffix in {".gz", ".zip", ".tar"}:
            continue
        text = label.sub("", path.read_text(encoding="utf-8", errors="replace"))
        paths.update(match for match in urls.findall(text))
        text = COMMENT_LINE.sub("", text)
        if mentions.search(text):
            if any(
                re.search(pattern, text, re.IGNORECASE)
                for pattern in whole_repo_patterns(escaped)
            ):
                whole = True
            weak = weak or re.search(WEAK_WHOLE_REPO, text) is not None
    # A bare git fetch/checkout beside a mention of the repository does not make the
    # rest of a mapped subset used; a clone, archive or download of it does.
    return paths, whole or (weak and not maps_subset(directory))
