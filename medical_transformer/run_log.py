from __future__ import annotations

import inspect
import json
import logging
import traceback
import uuid
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

logger = logging.getLogger("medical_transformer")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

_ACTIVE_RUN: ContextVar[RunContext | None] = ContextVar(
    "medical_transformer_active_run",
    default=None,
)
T = TypeVar("T")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def make_run_id(prefix: str) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{timestamp}_{uuid.uuid4().hex[:8]}"


@dataclass
class RunContext:
    """Persist run lifecycle events and the latest status without hiding errors."""

    run_id: str
    log_dir: Path
    phase: str
    metadata: dict[str, Any] = field(default_factory=dict)
    _token: Token[RunContext | None] | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.log_dir = Path(self.log_dir)
        self.events_path = self.log_dir / "events.jsonl"
        self.status_path = self.log_dir / "run_status.json"

    def __enter__(self) -> RunContext:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._token = _ACTIVE_RUN.set(self)
        self.event(status="started", message=f"{self.phase} started")
        self._write_status("running")
        return self

    def __exit__(self, exc_type, exc, _tb) -> bool:
        try:
            if exc is None:
                self.event(status="completed", message=f"{self.phase} completed")
                self._write_status("completed", finished_at=_now())
            else:
                self.event(
                    status="failed",
                    message=f"{self.phase} failed",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    traceback="".join(
                        traceback.format_exception(exc_type, exc, exc.__traceback__)
                    ),
                )
                self._write_status(
                    "failed",
                    finished_at=_now(),
                    error={"type": type(exc).__name__, "message": str(exc)},
                )
        finally:
            if self._token is not None:
                _ACTIVE_RUN.reset(self._token)
        return False

    def event(
        self,
        *,
        status: str,
        message: str,
        phase: str | None = None,
        **payload: Any,
    ) -> None:
        record = {
            "ts": _now(),
            "run_id": self.run_id,
            "phase": phase or self.phase,
            "status": status,
            "message": message,
            **self.metadata,
            **payload,
        }
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=str, sort_keys=True) + "\n")
        log_fn = logger.error if status == "failed" else logger.info
        log_fn("[%s] %s", record["phase"], message)

    @contextmanager
    def step(self, phase: str, **payload: Any) -> Iterator[None]:
        self.event(
            phase=phase,
            status="started",
            message=f"{phase} started",
            **payload,
        )
        try:
            yield
        except Exception as exc:
            self.event(
                phase=phase,
                status="failed",
                message=f"{phase} failed",
                error_type=type(exc).__name__,
                error=str(exc),
                traceback="".join(traceback.format_exception(exc)),
                **payload,
            )
            raise
        else:
            self.event(
                phase=phase,
                status="completed",
                message=f"{phase} completed",
                **payload,
            )

    def _write_status(self, status: str, **extra: Any) -> None:
        started_at = _now()
        if self.status_path.exists():
            previous = json.loads(self.status_path.read_text())
            started_at = previous.get("started_at", started_at)
        payload = {
            "run_id": self.run_id,
            "phase": self.phase,
            "status": status,
            "started_at": started_at,
            "finished_at": None,
            "error": None,
            **self.metadata,
            **extra,
        }
        tmp_path = self.status_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, default=str, sort_keys=True))
        tmp_path.replace(self.status_path)


def record_event(
    *, status: str, message: str, phase: str | None = None, **payload: Any
) -> None:
    run = _ACTIVE_RUN.get()
    if run is not None:
        run.event(status=status, message=message, phase=phase, **payload)


def logged_operation(
    phase: str,
    *,
    cache_arg: str = "cache_dir",
    default_cache: str | Path = "artifacts",
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Wrap an artifact entry point in its own local lifecycle journal."""

    def decorate(func: Callable[..., T]) -> Callable[..., T]:
        signature = inspect.signature(func)

        @wraps(func)
        def wrapped(*args: Any, **kwargs: Any) -> T:
            bound = signature.bind_partial(*args, **kwargs)
            cache_dir = Path(bound.arguments.get(cache_arg, default_cache))
            run_id = make_run_id(phase.replace(".", "_"))
            context = RunContext(
                run_id=run_id,
                log_dir=cache_dir / "_runs" / run_id,
                phase=phase,
            )
            with context:
                return func(*args, **kwargs)

        return wrapped

    return decorate
