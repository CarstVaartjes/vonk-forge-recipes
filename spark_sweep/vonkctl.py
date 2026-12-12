"""A thin, safe wrapper around the ``vonkctl`` command line in JSON mode.

Every call goes through :class:`Vonkctl`, so the owner's profiles can never be
written by accident: a profile write must name its profile explicitly, and
the owner's profiles (policy/sweep.json) are refused unless the caller opts in for one deliberate restore.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from pydantic import ValidationError

from recipe_tooling.qualification.sweep_settings import SETTINGS

from .sweep_contract import CliObservationReply

OWNER_PROFILES = SETTINGS.owner_profiles.numbers
PROFILE_WRITES = frozenset(
    {"add", "remove", "configure", "import", "load", "cancel", "delete"}
)
_KEY_NAMESPACE = uuid.UUID("6f1d1a5e-5b0c-4d7e-9a53-0d6c5b2a7e11")

# (argv, timeout seconds) -> (exit code, stdout, stderr)
Runner = Callable[[Sequence[str], float], tuple[int, str, str]]


def request_key(*parts: object) -> str:
    """A deterministic request UUID, so a restarted run reconnects to its work."""
    return str(uuid.uuid5(_KEY_NAMESPACE, "|".join(str(part) for part in parts)))


#: The installed vonkctl names a Controller on another control contract (vonk-forge
#: ``ClientCode.CONTRACT_MISMATCH``): decision ``exit``, recovery ``vonkctl update --apply``.
CLIENT_CONTRACT_MISMATCH = "client.contract_mismatch"


class LoginCode(StrEnum):
    """Codes a fresh ``vonkctl auth login`` heals: no stored login (vonk-forge
    ``ClientCode.NOT_CONFIGURED``) or a token the Controller refuses (its 401 codes)."""

    NOT_CONFIGURED = "client.not_configured"
    CONTROLLER_REFUSED = "controller.authentication_required"
    CATALOG_REFUSED = "catalog.authentication_required"
    HTTP_401 = "http.401"


LOGIN_CODES = frozenset(LoginCode)


class ContractObserver(Protocol):
    """Told, from any thread, what Controller commands met or no longer meet the mismatch."""

    def contract_mismatch(self, command: tuple[str, ...]) -> None: ...

    def controller_answered(self, command: tuple[str, ...]) -> None: ...


class OwnerProfileError(ValueError):
    """A write that would touch a profile the sweep does not own."""


class VonkctlError(RuntimeError):
    """vonkctl failed or returned an error document."""

    def __init__(self, argv: Sequence[str], reply: Reply | None, message: str) -> None:
        super().__init__(message)
        self.argv = tuple(argv)
        self.reply = reply

    @property
    def code(self) -> str:
        return self.reply.code if self.reply else ""


class VonkctlTimeout(VonkctlError):
    """The command did not finish within its time limit; what it had printed is kept."""

    def __init__(
        self,
        argv: Sequence[str],
        reply: Reply | None,
        message: str,
        *,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        super().__init__(argv, reply, message)
        self.stdout = stdout
        self.stderr = stderr


class VonkctlTransportError(VonkctlError):
    """No authoritative JSON reply; observe or retry without spending an attempt."""


@dataclass(frozen=True)
class Reply:
    argv: tuple[str, ...]
    exit_code: int
    document: Any
    stderr: str
    stdout: str = ""

    @property
    def is_transport_error(self) -> bool:
        return self.document is None or (
            isinstance(self.document, dict)
            and "observation" in self.document
            and not self.is_error_document
        )

    @property
    def code(self) -> str:
        """The failure document's code (else its ``error_type``); empty without one."""
        if isinstance(self.document, dict):
            return str(
                self.document.get("code") or self.document.get("error_type") or ""
            )
        return ""

    def require_document(self) -> Any:
        """Keep missing replies and local observation envelopes out of validators."""
        if self.is_transport_error:
            raise VonkctlTransportError(self.argv, self, self.error_text)
        return self.document

    @property
    def is_contract_mismatch(self) -> bool:
        """The typed code only: no message matching."""
        document = self.document
        return (
            isinstance(document, dict)
            and document.get("code") == CLIENT_CONTRACT_MISMATCH
        )

    @property
    def is_error_document(self) -> bool:
        return isinstance(self.document, dict) and "error_type" in self.document

    @property
    def ok(self) -> bool:
        return (
            self.exit_code == 0
            and not self.is_error_document
            and not self.is_transport_error
        )

    @property
    def is_not_found(self) -> bool:
        """The installed CLI's declared Controller absence, never a read error guess."""
        document = self.document
        return (
            self.exit_code != 0
            and isinstance(document, dict)
            and document.get("error_type") == "control_api"
            and document.get("code") == "controller.not_found"
        )

    @property
    def error_text(self) -> str:
        if self.is_transport_error:
            if self.document is None:
                cause = (
                    "empty JSON stdout"
                    if not self.stdout.strip()
                    else "stdout is not a non-null JSON reply"
                )
            else:
                try:
                    observation = CliObservationReply.model_validate(
                        self.document
                    ).observation
                except ValidationError:
                    cause = "unreadable CLI observation envelope"
                else:
                    cause = f"CLI observation {observation.status}"
                    if observation.error:
                        cause += f": {observation.error}"
            return ": ".join(
                part
                for part in (f"exit {self.exit_code}", cause, self.stderr.strip())
                if part
            )[:500]
        if isinstance(self.document, dict):
            parts = [
                str(self.document.get(name))
                for name in ("code", "detail", "error")
                if self.document.get(name)
            ]
            if parts:
                return ": ".join(parts)
        return (self.stderr or f"exit {self.exit_code}").strip()[:500]


def _kill_group(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def subprocess_runner(argv: Sequence[str], timeout: float) -> tuple[int, str, str]:
    """Run one command in its own session, so an interrupt or a timeout really ends it.

    The child is not in our terminal's process group (Ctrl-C reaches only us) and it
    inherits no ignored SIGINT; on an interrupt, a timeout or any other exit from this
    function its whole process group is killed.
    """
    process = subprocess.Popen(
        list(argv),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as error:
        _kill_group(process)
        out, err = process.communicate()
        raise VonkctlTimeout(
            argv,
            None,
            f"{argv[0]} timed out after {timeout}s",
            stdout=out or "",
            stderr=err or "",
        ) from error
    except BaseException:
        _kill_group(process)
        process.wait()
        raise
    return process.returncode, out, err


def _parse(text: str) -> Any:
    text = text.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        return None


class Vonkctl:
    def __init__(
        self,
        executable: str = "vonkctl",
        *,
        runner: Runner = subprocess_runner,
        timeout: float = 180.0,
    ) -> None:
        self.executable = executable
        self.runner = runner
        self.timeout = timeout
        #: Set by the sweep; absent, a contract mismatch is just an error reply.
        self.observer: ContractObserver | None = None

    def run(
        self,
        *args: str,
        profile: int | None = None,
        timeout: float | None = None,
        allow_owner_write: bool = False,
    ) -> Reply:
        """One call. A typed contract mismatch is only reported; the main loop owns the answer."""
        reply = self.run_once(
            *args, profile=profile, timeout=timeout, allow_owner_write=allow_owner_write
        )
        observer = self.observer
        if observer is not None:
            if reply.is_contract_mismatch:
                observer.contract_mismatch(args[:2])
            elif reply.ok:
                observer.controller_answered(args[:2])
        return reply

    def run_once(
        self,
        *args: str,
        profile: int | None = None,
        timeout: float | None = None,
        allow_owner_write: bool = False,
    ) -> Reply:
        self._guard(args, profile, allow_owner_write=allow_owner_write)
        argv = [self.executable, "--json", "--no-input"]
        if profile is not None:
            argv += ["--profile", str(profile)]
        argv += list(args)
        try:
            code, out, err = self.runner(argv, timeout or self.timeout)
        except VonkctlTimeout as error:
            # Evidence is never lost: what the command printed before the limit stays.
            stderr = "\n".join(part for part in (str(error), error.stderr) if part)
            return Reply(tuple(argv), 124, _parse(error.stdout), stderr, error.stdout)
        except OSError as error:
            # The binary is missing (``vonkctl update --apply`` replaces it atomically) or
            # cannot be spawned: infrastructure, like a timeout. No document, so the
            # callers pause and retry.
            return Reply(tuple(argv), 127, None, f"{type(error).__name__}: {error}")
        document = _parse(out)
        return Reply(tuple(argv), code, document, err, out)

    def call(
        self,
        *args: str,
        profile: int | None = None,
        timeout: float | None = None,
        tolerate: Sequence[int] = (),
        allow_owner_write: bool = False,
    ) -> Any:
        """Run a command and return its document; raise on failure.

        ``tolerate`` lists exit codes that still carry a meaningful document
        (a blocked review exits 2, a partial operation exits 1).
        """
        reply = self.run(
            *args, profile=profile, timeout=timeout, allow_owner_write=allow_owner_write
        )
        document = reply.require_document()
        failed = reply.is_error_document
        if reply.exit_code != 0 and reply.exit_code not in tolerate:
            failed = True
        if failed:
            raise VonkctlError(reply.argv, reply, reply.error_text)
        return document

    @staticmethod
    def _guard(
        args: Sequence[str], profile: int | None, *, allow_owner_write: bool
    ) -> None:
        if len(args) >= 2 and args[0] == "profile" and args[1] in PROFILE_WRITES:
            if profile is None:
                raise OwnerProfileError(
                    "profile writes need an explicit --profile (the default is the owner's profile 1)"
                )
            if profile in OWNER_PROFILES and not allow_owner_write:
                raise OwnerProfileError(f"refusing to write owner profile {profile}")
        if args and args[0] == "run":
            raise OwnerProfileError(
                "vonkctl run edits a profile; the sweep never uses it"
            )
