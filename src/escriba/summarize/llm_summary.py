"""LLM-based summarization for transcriptions."""

from __future__ import annotations

import atexit
import concurrent.futures
import functools
import json
import logging
import os
import random
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

LLM_TIMEOUT_SECONDS = 30
LLM_MAX_RETRIES = 3
LLM_RETRY_BASE_DELAY_SECONDS = 1.0
LOCAL_MODEL_MAX_ATTEMPTS = 2
_LOCAL_MODEL_LOAD_TIMEOUT = 600  # seconds; cold weight load into RAM (generous)
_LOCAL_GENERATION_TIMEOUT = 300  # seconds; token generation only
# Parent ProcessPool wait exceeds load+gen so IPC/scheduling skew does not kill
# a worker that met both internal budgets.
_LOCAL_INFERENCE_PARENT_GRACE_SECONDS = 60
# How often a worker checks whether its parent is still alive (#215).
_ORPHAN_WATCHDOG_POLL_SECONDS = 5.0
# How long the startup sweep waits for SIGTERM before escalating to SIGKILL.
_ORPHAN_REAP_GRACE_SECONDS = 5.0
# Bounded wait for the inference lock during shutdown; see _LocalInferenceProcess.
_SHUTDOWN_LOCK_TIMEOUT = 2.0
# Join budget while quitting; kept small because this blocks the AppKit main thread.
_QUIT_TERM_JOIN_TIMEOUT = 1.0
_QUIT_KILL_JOIN_TIMEOUT = 0.5
# Retries for snapshotting the pool's worker map while it may be mutating.
_WORKER_SNAPSHOT_ATTEMPTS = 3
# Command-line markers identifying a ProcessPoolExecutor worker or its tracker.
_ORPHAN_CMD_MARKERS = ("multiprocessing.spawn", "multiprocessing.resource_tracker")

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Model listing cache (T4)
# ---------------------------------------------------------------------------
_models_cache: dict[str, Any] | None = None
_models_cache_time: float = 0.0
_models_cache_lock = threading.Lock()
_MODELS_CACHE_TTL = 300.0  # seconds


def invalidate_models_cache() -> None:
    """Discard the cached model list (e.g. after API keys change)."""
    global _models_cache_time
    with _models_cache_lock:
        _models_cache_time = 0.0


DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_CLAUDE_MODEL = "claude-sonnet-4-6-20250514"

# Local model presets ordered by RAM requirement (ascending). The 26B model
# (~14.5 GB) swaps on 16 GB machines; 24 GB is the minimum safe tier once the
# ASR model has released its Metal cache.
LOCAL_MODEL_PRESETS: list[tuple[int, str]] = [
    (8, "mlx-community/gemma-4-e4b-it-4bit"),
    (24, "mlx-community/gemma-4-26b-a4b-it-4bit"),
]

# ASR presets by RAM: (backend, model_size). cohere-2b peaks ~2.6 GB Metal.
ASR_PRECISION_TIER_MIN_RAM_GB = 24
ASR_LIGHT_PRESET: tuple[str, str] = ("mlx-audio", "cohere-nano")
ASR_PRECISION_PRESET: tuple[str, str] = ("mlx-audio", "cohere-2b")


# The app stores the HuggingFace token as HUGGINGFACE_TOKEN (used by the
# speaker-diarization path, which passes it explicitly). huggingface_hub — which
# backs mlx_lm.load's model downloads — only auto-reads HF_TOKEN /
# HUGGINGFACE_HUB_TOKEN, so without this mirror the token is silently ignored and
# downloads fall back to throttled anonymous access.
_HF_HUB_TOKEN_ENV_VARS = ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN")


def ensure_hf_hub_token_env() -> None:
    """Mirror HUGGINGFACE_TOKEN into the env vars huggingface_hub reads."""
    token = os.environ.get("HUGGINGFACE_TOKEN", "").strip()
    if not token:
        return
    for var in _HF_HUB_TOKEN_ENV_VARS:
        if not os.environ.get(var, "").strip():
            os.environ[var] = token


def _model_cache_dir(model_id: str):
    """Local HF cache directory for a repo id (whether or not it exists yet)."""
    from pathlib import Path

    from huggingface_hub.constants import HF_HUB_CACHE

    folder = "models--" + model_id.replace("/", "--")
    return Path(HF_HUB_CACHE) / folder


def model_cache_size_bytes(model_id: str) -> int:
    """Bytes downloaded for a model: completed files plus the in-flight partial.

    Counts files resolved through the latest snapshot (which excludes orphaned
    or stale blobs left by interrupted downloads) plus any ``.incomplete`` blob
    still streaming, so the value tracks real progress and stays within the
    repo's total size.
    """
    base = _model_cache_dir(model_id)
    total = 0

    snapshots = base / "snapshots"
    if snapshots.is_dir():
        revisions = [d for d in snapshots.iterdir() if d.is_dir()]
        if revisions:
            latest = max(revisions, key=lambda d: d.stat().st_mtime)
            for root, _dirs, files in os.walk(latest):
                for name in files:
                    try:
                        total += os.stat(os.path.join(root, name)).st_size
                    except OSError:
                        continue

    blobs = base / "blobs"
    if blobs.is_dir():
        for entry in blobs.iterdir():
            if entry.name.endswith(".incomplete"):
                try:
                    total += entry.stat().st_size
                except OSError:
                    continue
    return total


def is_model_cached(model_id: str) -> bool:
    """True if the model is fully downloaded (a snapshot exists, no partial blobs)."""
    base = _model_cache_dir(model_id)
    snapshots = base / "snapshots"
    if not snapshots.is_dir() or not any(d.is_dir() for d in snapshots.iterdir()):
        return False
    blobs = base / "blobs"
    if blobs.is_dir():
        for entry in blobs.iterdir():
            if entry.name.endswith(".incomplete"):
                return False
    return True


def hf_repo_total_bytes(model_id: str) -> int:
    """Total download size of a repo from the Hub, or 0 if it can't be resolved."""
    try:
        from huggingface_hub import HfApi

        ensure_hf_hub_token_env()
        info = HfApi().model_info(model_id, files_metadata=True)
        total = 0
        for sibling in info.siblings or []:
            size = getattr(sibling, "size", None)
            if size:
                total += size
        return total
    except Exception:  # noqa: BLE001 - size is best-effort for a progress bar
        logger.debug("Could not resolve repo size for %s", model_id, exc_info=True)
        return 0


def download_model_snapshot(model_id: str) -> str:
    """Fetch all model files to the local cache, authenticated and resumable.

    Uses snapshot_download (not mlx_lm.load) so we do not load ~GBs of weights
    into RAM just to cache files, and enables hf_transfer for fast, robust
    transfers. Runs without any inference timeout — call from a background
    thread.
    """
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    ensure_hf_hub_token_env()
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=model_id)


@functools.lru_cache(maxsize=1)
def get_system_ram_gb() -> int:
    """Return total system RAM in GB (macOS only).

    Memoized — RAM is constant for the process, so this avoids forking a
    ``sysctl`` subprocess on every recommend_model() call (e.g. per notes request).
    """
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True)
        return int(out.strip()) // (1024 ** 3)
    except (OSError, subprocess.SubprocessError, ValueError):
        logger.debug("Failed to detect system RAM", exc_info=True)
        return 0


def recommend_model() -> str | None:
    """Pick the best local model for this machine's RAM.

    Returns a HuggingFace repo ID or None if RAM is too low.
    """
    ram_gb = get_system_ram_gb()
    best = None
    for min_ram, repo_id in LOCAL_MODEL_PRESETS:
        if ram_gb >= min_ram:
            best = repo_id
    return best


def recommend_asr_preset() -> tuple[str, str]:
    """Pick the ``(backend, model_size)`` ASR preset for this machine's RAM."""
    if get_system_ram_gb() >= ASR_PRECISION_TIER_MIN_RAM_GB:
        return ASR_PRECISION_PRESET
    return ASR_LIGHT_PRESET


class _LocalModelCache:
    """Hybrid cache: lazy-load on first call, evict after TTL of inactivity."""

    def __init__(self, ttl: int = 300):
        self._model: Any = None
        self._tokenizer: Any = None
        self._model_id: str | None = None
        self._last_used: float = 0
        self._ttl = ttl
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None

    def get(self, model_id: str):
        """Return (model, tokenizer), loading if needed. Returns (None, None) on failure."""
        with self._lock:
            if self._model is not None and self._model_id == model_id:
                self._last_used = time.time()
                return self._model, self._tokenizer

            # Different model requested — evict old one
            if self._model is not None and self._model_id != model_id:
                self._evict_unlocked()

            try:
                from mlx_lm import load

                ensure_hf_hub_token_env()
                logger.info("Loading local model: %s", model_id)
                loaded = load(model_id)
                model, tokenizer = loaded[0], loaded[1]
                self._model = model
                self._tokenizer = tokenizer
                self._model_id = model_id
                self._last_used = time.time()
                self._start_eviction_timer()
                logger.info("Local model loaded: %s", model_id)
                return model, tokenizer
            except ImportError:
                logger.warning("mlx-lm not installed — local models unavailable")
                return None, None
            except (MemoryError, RuntimeError) as e:
                logger.error("Failed to load model %s (likely OOM): %s", model_id, e)
                self._evict_unlocked()
                return None, None
            except OSError as e:
                logger.error(
                    "Failed to load local model %s: %s", model_id, e, exc_info=True
                )
                return None, None

    def evict(self) -> None:
        """Drop the cached model so the next call reloads from disk."""
        with self._lock:
            self._evict_unlocked()

    def _evict_unlocked(self):
        """Free model memory. Must be called under self._lock."""
        self._model = None
        self._tokenizer = None
        self._model_id = None
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _start_eviction_timer(self):
        if self._timer:
            self._timer.cancel()

        def _check():
            with self._lock:
                if self._model is None:
                    return
                if time.time() - self._last_used > self._ttl:
                    logger.info("Evicting local model after %ds idle", self._ttl)
                    self._evict_unlocked()
                else:
                    self._start_eviction_timer()

        self._timer = threading.Timer(60, _check)
        self._timer.daemon = True
        self._timer.start()


_model_cache = _LocalModelCache()


# ---------------------------------------------------------------------------
# T1: Subprocess-based local inference
# ---------------------------------------------------------------------------

_watchdog_started = False
_watchdog_lock = threading.Lock()


def _exit_when_orphaned(initial_ppid: int, poll_seconds: float) -> None:
    """Self-reap once this worker's parent is gone (#215).

    Pool workers stopped being daemonic in CPython 3.9, so when the app dies by
    AppKit teardown or SIGKILL nothing reaps them: launchd adopts the worker and
    its ~14 GB model stays resident until the machine is rebooted. Comparing
    against the parent observed at start rather than testing ``ppid == 1``
    detects reparenting without misfiring in a process legitimately owned by
    launchd -- which the app itself is.

    ``os._exit`` is deliberate: it skips atexit and interpreter finalization,
    neither of which has anything worth flushing here, and it cannot be blocked
    by a worker already wedged inside a Metal call.
    """
    while True:
        if os.getppid() != initial_ppid:
            os._exit(0)
        time.sleep(poll_seconds)


def _ensure_orphan_watchdog(parent_pid: int) -> None:
    """Start the parent-death watchdog once per worker process.

    ``parent_pid`` must be evaluated in the *parent* and passed in. Reading
    ``os.getppid()` here instead would lose the race where the parent dies
    during spawn: the child would then take 1 as its own baseline and never
    consider itself orphaned -- disarming the watchdog for exactly the worker
    that most needs it.

    Only ever called in a pool worker. Arming it in the parent would make the
    app exit on its own reparenting, which is normal for a launchd-owned app.
    """
    global _watchdog_started
    with _watchdog_lock:
        if _watchdog_started:
            return
        threading.Thread(
            target=_exit_when_orphaned,
            args=(parent_pid, _ORPHAN_WATCHDOG_POLL_SECONDS),
            name="mlx-orphan-watchdog",
            daemon=True,
        ).start()
        _watchdog_started = True


def _worker_init(parent_pid: int) -> None:
    """Pool worker bootstrap: arm the parent-death watchdog before any work.

    Runs as the ProcessPoolExecutor initializer, so the watchdog is live from
    worker startup rather than from the first task body.
    """
    _ensure_orphan_watchdog(parent_pid)


def _subprocess_run_inference(
    prompt: str,
    model_id: str,
    max_tokens: int,
    enable_thinking: bool,
) -> str | None:
    """Worker entry point — atomically load then generate with separate deadlines.

    Must be a top-level function so it is picklable by ProcessPoolExecutor.
    """
    def _load_model() -> bool:
        model, tokenizer = _model_cache.get(model_id)
        return model is not None and tokenizer is not None

    load_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        load_future = load_pool.submit(_load_model)
        try:
            loaded = load_future.result(timeout=_LOCAL_MODEL_LOAD_TIMEOUT)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError(
                f"Local model load timed out after {_LOCAL_MODEL_LOAD_TIMEOUT}s"
            ) from exc
    finally:
        load_pool.shutdown(wait=False, cancel_futures=True)

    if not loaded:
        return None

    gen_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        gen_future = gen_pool.submit(
            _run_local_generation_only,
            prompt,
            model_id,
            max_tokens,
            enable_thinking,
        )
        try:
            return gen_future.result(timeout=_LOCAL_GENERATION_TIMEOUT)
        except concurrent.futures.TimeoutError as exc:
            raise TimeoutError(
                f"Local inference timed out after {_LOCAL_GENERATION_TIMEOUT}s"
            ) from exc
    finally:
        gen_pool.shutdown(wait=False, cancel_futures=True)


class _LocalInferenceProcess:
    """Manages a single persistent worker subprocess for mlx-lm inference.

    Moving Metal GPU computation out of the server thread pool means:
    - The server's GIL is released while the parent thread waits on the future.
    - GPU saturation and long generations cannot starve status polling.
    - A subprocess crash is isolated: the worker restarts on the next call.
    """

    def __init__(self) -> None:
        self._executor: concurrent.futures.ProcessPoolExecutor | None = None
        self._lock = threading.RLock()
        # Set once shutdown starts and never cleared: the process is going away.
        self._shutting_down = False

    def _get_executor(self) -> concurrent.futures.ProcessPoolExecutor:
        with self._lock:
            if self._shutting_down:
                raise RuntimeError("Local inference is shutting down")
            if self._executor is None:
                self._executor = concurrent.futures.ProcessPoolExecutor(
                    max_workers=1,
                    initializer=_worker_init,
                    initargs=(os.getpid(),),
                )
            return self._executor

    def shutdown(self, *, lock_timeout: float = _SHUTDOWN_LOCK_TIMEOUT) -> None:
        """Kill the worker and drop the pool.

        Idempotent and safe to call when no pool has been created. This is the
        supported entry point for callers outside this module -- the app must
        not reach into ``_reset_executor``.

        Deliberately does *not* block on the lock the way ``_reset_executor``
        does: ``run`` holds it across a wait of up to ~16 minutes, and quit runs
        on the main thread. Waiting would freeze the app whenever a summary is
        in flight -- precisely when the user force-quits, stranding the very
        worker this is meant to reap. If the lock is busy we kill the workers
        anyway; the in-flight ``run`` then sees a broken pool and resets it
        through its own exception path.
        """
        # Raised before the lock attempt so a run() blocked on the lock sees it
        # the moment it wakes, rather than rebuilding the pool we just killed.
        self._shutting_down = True
        acquired = self._lock.acquire(timeout=lock_timeout)
        try:
            executor = self._executor
            if executor is None:
                return
            # Short joins: this runs on the AppKit main thread during quit, and
            # the default 5s + 2s budget is a visible beachball. The worker has
            # default SIGTERM disposition and needs far less; anything that does
            # outlive it is caught by its own parent-death watchdog.
            self._terminate_workers(
                executor,
                term_join_timeout=_QUIT_TERM_JOIN_TIMEOUT,
                kill_join_timeout=_QUIT_KILL_JOIN_TIMEOUT,
            )
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                logger.debug("Inference pool shutdown failed", exc_info=True)
            if acquired:
                self._executor = None
        finally:
            if acquired:
                self._lock.release()

    def _reset_executor(self, *, kill_workers: bool = False) -> None:
        with self._lock:
            if self._executor is not None:
                if kill_workers:
                    self._terminate_workers(self._executor)
                try:
                    self._executor.shutdown(wait=False, cancel_futures=True)
                except Exception:
                    pass
                self._executor = None

    @staticmethod
    def _terminate_workers(
        executor: concurrent.futures.ProcessPoolExecutor,
        *,
        term_join_timeout: float = 5.0,
        kill_join_timeout: float = 2.0,
    ) -> None:
        """Forcibly kill the pool's worker processes.

        ``shutdown(cancel_futures=True)`` only cancels *pending* futures — a
        worker already executing keeps running to completion, holding the MLX
        model and GPU memory indefinitely. On timeout we must kill it (#100).
        The worker set lives in the private ``_processes`` dict
        ({pid: multiprocessing.Process}).
        """
        procs = getattr(executor, "_processes", None)
        if not procs:
            return
        # shutdown() may call this without the lock, concurrently with the
        # pool's own manager thread mutating _processes. dict() copies in a
        # single operation rather than iterating, so a mutation has a much
        # smaller window to invalidate it.
        workers = None
        for _attempt in range(_WORKER_SNAPSHOT_ATTEMPTS):
            try:
                workers = list(dict(procs).values())
                break
            except RuntimeError:
                continue
        if workers is None:
            logger.warning("Could not snapshot inference workers to terminate")
            return
        for proc in workers:
            try:
                if proc.is_alive():
                    proc.terminate()
            except Exception:
                logger.warning("Failed to terminate inference worker", exc_info=True)
        for proc in workers:
            try:
                proc.join(timeout=term_join_timeout)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=kill_join_timeout)
            except Exception:
                logger.warning("Failed to kill inference worker", exc_info=True)

    def run(
        self,
        prompt: str,
        model_id: str,
        max_tokens: int,
        enable_thinking: bool,
    ) -> str | None:
        job_timeout = _LOCAL_MODEL_LOAD_TIMEOUT + _LOCAL_GENERATION_TIMEOUT
        parent_timeout = job_timeout + _LOCAL_INFERENCE_PARENT_GRACE_SECONDS
        for attempt in range(LOCAL_MODEL_MAX_ATTEMPTS):
            # Checked every attempt, not just the first: a shutdown that loses
            # the lock race breaks the in-flight pool, and retrying that here
            # would spawn a fresh 14 GB worker as the app exits -- orphaning it.
            if self._shutting_down:
                logger.info("Declining local inference: shutdown in progress")
                return None
            with self._lock:
                try:
                    executor = self._get_executor()
                    future = executor.submit(
                        _subprocess_run_inference,
                        prompt,
                        model_id,
                        max_tokens,
                        enable_thinking,
                    )
                except RuntimeError as exc:
                    # BrokenProcessPool subclasses RuntimeError. Returning here
                    # would leave the dead pool installed and every later
                    # summary silently failing for the life of the app, so only
                    # a real shutdown gives up; anything else rebuilds.
                    if self._shutting_down:
                        logger.info("Local inference unavailable: %s", exc)
                        return None
                    logger.warning("Local inference pool unusable: %s", exc)
                    self._reset_executor()
                    continue
                try:
                    return future.result(timeout=parent_timeout)
                except TimeoutError as exc:
                    self._reset_executor(kill_workers=True)
                    msg = str(exc)
                    if msg.startswith(
                        ("Local model load timed out", "Local inference timed out after")
                    ):
                        raise
                    raise TimeoutError(
                        f"Local inference timed out after {job_timeout}s"
                    ) from exc
                except ImportError:
                    logger.warning("mlx-lm not installed — local models unavailable")
                    return None
                except (MemoryError, RuntimeError) as exc:
                    logger.error(
                        "Local inference subprocess failed (attempt %d/%d): %s",
                        attempt + 1,
                        LOCAL_MODEL_MAX_ATTEMPTS,
                        exc,
                    )
                    self._reset_executor()
                    if attempt >= LOCAL_MODEL_MAX_ATTEMPTS - 1:
                        return None
                except Exception as exc:
                    logger.error("Local inference subprocess error: %s", exc)
                    self._reset_executor()
                    return None
        return None


_local_inference_process = _LocalInferenceProcess()


def shutdown_local_inference() -> None:
    """Reap the persistent local-inference worker (#215).

    Registered below as an atexit hook and called explicitly from the menu bar
    quit path, which tears down through AppKit and never reaches atexit.
    """
    try:
        _local_inference_process.shutdown()
    except Exception:
        logger.warning("Local inference shutdown failed", exc_info=True)


# concurrent.futures registers its own _python_exit via threading._register_atexit,
# and CPython runs those (joining the pool, which blocks on the in-flight
# generation for up to 900s) *before* plain atexit callbacks -- so a plain
# atexit hook would fire only after the wait it exists to prevent. Registering
# on the same list after that import puts us ahead of it in LIFO order.
try:
    threading._register_atexit(shutdown_local_inference)  # type: ignore[attr-defined]
    _registered_ahead_of_pool_exit = True
except AttributeError:  # pragma: no cover - CPython internal, present since 3.9
    atexit.register(shutdown_local_inference)
    _registered_ahead_of_pool_exit = False


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _signal_pid(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        pass
    except OSError:
        logger.debug("Could not signal orphaned worker %d", pid, exc_info=True)


def _find_orphaned_worker_pids() -> list[int]:
    """PIDs of pool workers from previous runs that launchd has adopted.

    A worker belonging to a *live* Escriba is parented to that app, not to
    launchd, so restricting the sweep to ``PPID 1`` keeps a concurrently running
    instance's in-flight inference safe.
    """
    if sys.prefix == sys.base_prefix:
        # Outside a venv, sys.prefix is a shared interpreter prefix and would
        # match other applications' pool workers. Ownership is unprovable here.
        logger.debug("Not running from a venv; skipping the orphan sweep")
        return []

    try:
        completed = subprocess.run(
            ["ps", "-Ao", "pid=,ppid=,command="],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except Exception:
        logger.debug("Could not enumerate processes for the orphan sweep", exc_info=True)
        return []

    self_pid = os.getpid()
    pids: list[int] = []
    for line in completed.stdout.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) < 3:
            continue
        pid_text, ppid_text, command = parts
        if ppid_text != "1" or sys.prefix not in command:
            continue
        if not any(marker in command for marker in _ORPHAN_CMD_MARKERS):
            continue
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid != self_pid:
            pids.append(pid)
    return pids


def reap_orphaned_inference_workers(
    *, grace_seconds: float = _ORPHAN_REAP_GRACE_SECONDS
) -> int:
    """SIGTERM inference workers stranded by earlier app runs (#215).

    Existing installs already carry orphans that no amount of new shutdown code
    can reach, and each one pins ~14 GB. Running this at startup is what makes
    the fix retroactive. Returns the number of processes signalled.
    """
    pids = _find_orphaned_worker_pids()
    if not pids:
        return 0

    logger.warning(
        "Reaping %d orphaned inference worker(s) left by a previous run: %s",
        len(pids),
        ", ".join(str(pid) for pid in pids),
    )
    for pid in pids:
        _signal_pid(pid, signal.SIGTERM)

    # Re-check liveness before escalating so a worker that already exited on
    # SIGTERM is not signalled again. This narrows, but cannot close, the
    # PID-reuse window: a recycled PID reads as alive. Must run at least once
    # even when the grace is zero.
    deadline = time.monotonic() + grace_seconds
    survivors = [pid for pid in pids if _pid_alive(pid)]
    while survivors and time.monotonic() < deadline:
        time.sleep(0.25)
        survivors = [pid for pid in survivors if _pid_alive(pid)]
    for pid in survivors:
        logger.warning("Orphaned worker %d ignored SIGTERM; sending SIGKILL", pid)
        _signal_pid(pid, signal.SIGKILL)

    return len(pids)


def configure_local_cache(ttl: int = 300) -> None:
    """Update the cache TTL (called from app startup with config values)."""
    global _model_cache
    _model_cache = _LocalModelCache(ttl=ttl)


def _sleep_retry_backoff(attempt: int) -> None:
    """Exponential backoff with jitter between transient cloud retries."""
    delay = LLM_RETRY_BASE_DELAY_SECONDS * (2**attempt)
    jitter = random.uniform(0, delay * 0.25)
    time.sleep(delay + jitter)


def _http_status_from_error(exc: BaseException) -> int | None:
    """Best-effort HTTP status extraction from provider SDK exceptions."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    if response is not None:
        response_status = getattr(response, "status_code", None)
        if isinstance(response_status, int):
            return response_status
    return None


def _is_transient_api_error(exc: BaseException) -> bool:
    """Return True for rate limits and server-side errors worth retrying."""
    try:
        from anthropic import APIStatusError, InternalServerError, RateLimitError

        if isinstance(exc, (RateLimitError, InternalServerError)):
            return True
        if isinstance(exc, APIStatusError):
            status = exc.status_code
            return status == 429 or status >= 500
    except ImportError:
        pass

    status = _http_status_from_error(exc)
    if status is not None:
        if status == 429 or status >= 500:
            return True
        if 400 <= status < 500:
            return False

    name = type(exc).__name__.lower()
    if any(token in name for token in ("ratelimit", "overloaded", "timeout")):
        return True
    if "server" in name and "error" in name:
        return True
    return False


def _call_with_timeout(func: Callable[[], T], timeout_seconds: float) -> T:
    """Run ``func`` on a worker thread and fail fast if it exceeds the deadline."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = pool.submit(func)
    try:
        return future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError as exc:
        future.cancel()
        raise TimeoutError(
            f"LLM call timed out after {timeout_seconds}s"
        ) from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _retry_cloud_call(label: str, func: Callable[[], T]) -> T:
    """Retry transient cloud failures with exponential backoff."""
    last_exc: BaseException | None = None
    for attempt in range(LLM_MAX_RETRIES):
        try:
            return _call_with_timeout(func, LLM_TIMEOUT_SECONDS)
        except TimeoutError as exc:
            last_exc = exc
            logger.warning(
                "%s timed out (attempt %d/%d)",
                label,
                attempt + 1,
                LLM_MAX_RETRIES,
            )
        except Exception as exc:
            if not _is_transient_api_error(exc):
                raise
            last_exc = exc
            logger.warning(
                "%s transient failure (attempt %d/%d): %s",
                label,
                attempt + 1,
                LLM_MAX_RETRIES,
                exc,
            )
        if attempt < LLM_MAX_RETRIES - 1:
            _sleep_retry_backoff(attempt)
    assert last_exc is not None
    raise last_exc


def _make_gemini_client(api_key: str):
    """Build a Gemini client with request timeout when the SDK supports it."""
    from google import genai

    try:
        from google.genai import types

        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=LLM_TIMEOUT_SECONDS * 1000),
        )
    except (ImportError, AttributeError, TypeError):
        return genai.Client(api_key=api_key)


def _make_claude_client(api_key: str):
    """Build an Anthropic client with request timeout."""
    from anthropic import Anthropic

    return Anthropic(api_key=api_key, timeout=LLM_TIMEOUT_SECONDS)


def _gemini_generate_text(model_id: str, prompt: str) -> str:
    """Call Gemini generate_content; raises on failure after retries."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set")

    def _call() -> str:
        client = _make_gemini_client(api_key)
        response = client.models.generate_content(model=model_id, contents=prompt)
        if not response.text:
            raise ValueError("Empty response from Gemini")
        return response.text.strip()

    from escriba.app.observability import timed

    with timed("llm.gemini"):
        return _retry_cloud_call(f"Gemini({model_id})", _call)


def _claude_generate_text(
    model_id: str, prompt: str, *, max_tokens: int = 100
) -> str:
    """Call Claude messages.create; raises on failure after retries."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")

    def _call() -> str:
        client = _make_claude_client(api_key)
        message = client.messages.create(
            model=model_id,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        if not message.content:
            raise ValueError("Empty response from Claude")
        return message.content[0].text.strip()

    from escriba.app.observability import timed

    with timed("llm.claude"):
        return _retry_cloud_call(f"Claude({model_id})", _call)


def resolve_provider_and_model(model: str) -> tuple[str, str | None]:
    """Resolve a model string to (provider, model_id).

    Accepts a provider shorthand ("gemini", "claude", "local", "auto") or a
    full model ID like "gemini-2.5-flash" or "mlx-community/gemma-4-e4b-it-4bit".

    "auto" cascade: local (if RAM sufficient + mlx-lm available) → gemini
    (if key set) → claude (if key set) → (None, None).
    """
    m = model.lower().strip()

    if m == "auto":
        return _resolve_auto()
    if m == "local":
        repo = os.getenv("LOCAL_LLM_MODEL", "").strip() or recommend_model()
        return ("local", repo) if repo else _resolve_auto_remote()
    if m.startswith("mlx-community/") or m.startswith("mlx-community\\"):
        return "local", m
    if m == "gemini":
        return "gemini", os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    if m == "claude":
        return "claude", os.getenv("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL)
    if m.startswith("gemini"):
        return "gemini", m
    if m.startswith("claude"):
        return "claude", m
    # Unknown — try gemini as fallback
    logger.warning("Unknown model prefix %r, assuming gemini", model)
    return "gemini", m


def _resolve_auto() -> tuple[str, str | None]:
    """Auto-select: local first, then remote if keys available, else None."""
    # Try local
    recommended = recommend_model()
    if recommended:
        try:
            import mlx_lm as _  # noqa: F401

            return "local", recommended
        except ImportError:
            pass

    return _resolve_auto_remote()


def _resolve_auto_remote() -> tuple[str, str | None]:
    """Fall back to remote providers if API keys are set."""
    if os.getenv("GEMINI_API_KEY", "").strip():
        return "gemini", os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        return "claude", os.getenv("ANTHROPIC_MODEL", DEFAULT_CLAUDE_MODEL)
    return "none", None


def _build_summary_prompt(transcript: str) -> str:
    return f"""You are an expert meeting and call analyst. Read the transcript and produce a structured summary.

<transcript>
{transcript}
</transcript>

<instructions>
- Base every value strictly on the transcript; do not invent details.
- Write all values in the SAME LANGUAGE as the transcript. If it is in Spanish, use correct orthography: acentos (á, é, í, ó, ú), ñ, ü, and the opening signs ¿ and ¡.
- Leave an array empty ([]) when the transcript has no relevant items for it.
</instructions>

<output_format>
Respond with ONLY a valid JSON object — no markdown, no code fences, no commentary — using exactly this shape:
{{
  "summary": "Executive summary in 3-5 sentences",
  "key_points": ["key point 1", "key point 2"],
  "action_items": [
    {{
      "task": "task description",
      "assignee": "person if mentioned, else empty string",
      "due_date": "date if mentioned, else empty string"
    }}
  ],
  "decisions": ["decision 1", "decision 2"],
  "topics": ["topic 1", "topic 2"]
}}
</output_format>"""


def generate_summary(
    transcript: str,
    model: str = "gemini",
    output_path: Path | None = None,
) -> dict[str, Any] | None:
    """
    Genera un resumen de la transcripción usando un LLM.

    Accepts a provider name ("gemini"/"claude") or a full model ID.
    """
    provider, model_id = resolve_provider_and_model(model)
    if provider == "local":
        return _generate_summary_local(transcript, output_path, model_id=model_id)
    elif provider == "gemini":
        gemini_model = model_id or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        return _generate_summary_gemini(transcript, output_path, model_id=gemini_model)
    elif provider == "claude":
        claude_model = model_id or os.getenv("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL
        return _generate_summary_claude(transcript, output_path, model_id=claude_model)
    else:
        if provider == "none":
            logger.info("No AI provider available — skipping summary")
        else:
            logger.error("Unsupported provider: %s", provider)
        return None


def _parse_summary_json(response_text: str) -> dict[str, Any]:
    """Parse and normalize a JSON summary payload from model text."""
    if response_text.startswith("```json"):
        response_text = response_text[7:]
    if response_text.startswith("```"):
        response_text = response_text[3:]
    if response_text.endswith("```"):
        response_text = response_text[:-3]
    return json.loads(response_text.strip())


def _generate_summary_gemini(
    transcript: str, output_path: Path | None = None, *, model_id: str = DEFAULT_GEMINI_MODEL
) -> dict[str, Any] | None:
    """
    Genera resumen usando Google Gemini API.

    Args:
        transcript: Texto de la transcripción
        output_path: Ruta opcional donde guardar el resumen

    Returns:
        Diccionario con el resumen estructurado o None si falla
    """
    try:
        from google import genai  # noqa: F401
    except ImportError:
        logger.error(
            "google-genai not installed. Install with: pip install google-genai"
        )
        return None

    if not os.getenv("GEMINI_API_KEY"):
        logger.error("GEMINI_API_KEY environment variable not set")
        return None

    prompt = _build_summary_prompt(transcript)
    try:
        response_text = _gemini_generate_text(model_id, prompt)
        summary_data = _parse_summary_json(response_text)
    except json.JSONDecodeError as e:
        logger.error("Failed to parse Gemini response as JSON: %s", e)
        return None
    except ValueError as e:
        logger.error("Gemini summary failed: %s", e)
        return None
    except TimeoutError as e:
        logger.error("Gemini summary timed out: %s", e)
        return None
    except Exception as e:
        logger.error("Error generating summary with Gemini: %s", e, exc_info=True)
        return None

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        logger.info("Summary saved to: %s", output_path)

    return summary_data


def _generate_summary_claude(
    transcript: str, output_path: Path | None = None, *, model_id: str = DEFAULT_CLAUDE_MODEL
) -> dict[str, Any] | None:
    """
    Genera resumen usando Anthropic Claude API.

    Args:
        transcript: Texto de la transcripción
        output_path: Ruta opcional donde guardar el resumen

    Returns:
        Diccionario con el resumen estructurado o None si falla
    """
    try:
        from anthropic import Anthropic  # noqa: F401
    except ImportError:
        logger.error(
            "anthropic not installed. Install with: pip install anthropic"
        )
        return None

    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.error("ANTHROPIC_API_KEY environment variable not set")
        return None

    prompt = _build_summary_prompt(transcript)
    try:
        response_text = _claude_generate_text(model_id, prompt, max_tokens=2000)
        summary_data = _parse_summary_json(response_text)
    except json.JSONDecodeError as e:
        logger.error("Failed to parse Claude response as JSON: %s", e)
        return None
    except ValueError as e:
        logger.error("Claude summary failed: %s", e)
        return None
    except TimeoutError as e:
        logger.error("Claude summary timed out: %s", e)
        return None
    except Exception as e:
        logger.error("Error generating summary with Claude: %s", e, exc_info=True)
        return None

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        logger.info("Summary saved to: %s", output_path)

    return summary_data


def _generate_summary_local(
    transcript: str, output_path: Path | None = None, *, model_id: str | None = None
) -> dict[str, Any] | None:
    """Generate summary using a local MLX model."""
    if not model_id:
        model_id = recommend_model()
    if not model_id:
        logger.error("No local model available for this hardware")
        return None

    try:
        response_text = _call_llm_local(
            _build_summary_prompt(transcript),
            model_id,
            max_tokens=4096,
            enable_thinking=False,
        )
    except TimeoutError as e:
        logger.error("Local summary timed out: %s", e)
        return None
    if not response_text:
        return None

    try:
        summary_data = _parse_summary_json(response_text)

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as f:
                json.dump(summary_data, f, indent=2, ensure_ascii=False)
            logger.info("Summary saved to: %s", output_path)

        return summary_data
    except json.JSONDecodeError as e:
        logger.error("Failed to parse local model response as JSON: %s", e)
        logger.debug("Response text: %s", response_text[:500])
        return None


def _is_thinking_truncated(result: str | None) -> bool:
    """True when a generation reasoned but never reached its answer.

    Local generation results are tri-state: text (usable answer), ``""`` (the
    model spent its whole token budget in the thinking channel — see
    ``_extract_response``), and ``None`` (no output at all). Only the middle
    case is worth retrying with thinking disabled.
    """
    return result == ""


def _extract_response(text: str) -> str:
    """Extract the response portion from model output, stripping thinking blocks.

    Returns ``""`` when the model emitted only a thinking block; callers read
    that as truncated-before-answering (see ``_is_thinking_truncated``).
    """
    import re

    # Gemma 4 outputs: <|channel>thought\n...<|channel>response\n...
    # We want only the content after the last <|channel>response or <|channel>default
    match = re.search(r"<\|channel\>(?:response|default)\s*\n?(.*)", text, re.DOTALL)
    if match:
        return match.group(1).strip()

    # If only thinking channel is present (model ran out of tokens before
    # emitting the response channel), strip the thinking block entirely.
    thought_match = re.search(r"<\|channel\>thought\s*\n?(.*)", text, re.DOTALL)
    if thought_match:
        # The model never produced a response — return empty so callers
        # know the generation was incomplete.
        return ""

    # Strip any remaining special tokens the model may have leaked.
    cleaned = re.sub(r"<\|[^>]*\>", "", text).strip()
    return cleaned


def _run_local_generation_only(
    prompt: str,
    model_id: str,
    max_tokens: int,
    enable_thinking: bool,
    *,
    model: Any | None = None,
    tokenizer: Any | None = None,
) -> str | None:
    """Run one local MLX generation pass (model must already be in cache)."""
    if model is None or tokenizer is None:
        model, tokenizer = _model_cache.get(model_id)
        if model is None or tokenizer is None:
            raise RuntimeError(f"Failed to load local model: {model_id}")

    from mlx_lm import generate

    messages = [{"role": "user", "content": prompt}]
    template_kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": False,
        "enable_thinking": enable_thinking,
    }
    try:
        chat_prompt = tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        template_kwargs.pop("enable_thinking", None)
        chat_prompt = tokenizer.apply_chat_template(messages, **template_kwargs)

    with _model_cache._lock:
        result = generate(model, tokenizer, prompt=chat_prompt, max_tokens=max_tokens)
        _model_cache._last_used = time.time()

    if not result:
        return None
    return _extract_response(result)


def _run_local_generation(
    prompt: str,
    model_id: str,
    max_tokens: int,
    enable_thinking: bool,
) -> str | None:
    """Run one local MLX generation pass (loads model if needed)."""
    model, tokenizer = _model_cache.get(model_id)
    if model is None or tokenizer is None:
        raise RuntimeError(f"Failed to load local model: {model_id}")
    return _run_local_generation_only(
        prompt,
        model_id,
        max_tokens,
        enable_thinking,
        model=model,
        tokenizer=tokenizer,
    )


def _call_llm_local(
    prompt: str,
    model_id: str,
    max_tokens: int = 256,
    enable_thinking: bool = True,
) -> str | None:
    """Call a local MLX model via a persistent worker subprocess.

    Metal GPU work runs in a separate process so the GIL and GPU saturation
    cannot block HTTP status polling or other concurrent requests.
    Subprocess serialises calls (max_workers=1); crashes degrade gracefully.
    """
    try:
        import mlx_lm as _  # noqa: F401
    except ImportError:
        logger.warning("mlx-lm not installed — local models unavailable")
        return None

    from escriba.app.observability import timed

    with timed("llm.local"):
        result = _local_inference_process.run(
            prompt, model_id, max_tokens, enable_thinking
        )

    # An empty result means the model reasoned past its budget without ever
    # answering (see _is_thinking_truncated). Callers disable thinking to avoid
    # that, but say so out loud rather than returning nothing silently.
    if not result:
        logger.error(
            "Local model %s returned no usable text (max_tokens=%d, thinking=%s%s)",
            model_id,
            max_tokens,
            enable_thinking,
            ", truncated mid-reasoning" if _is_thinking_truncated(result) else "",
        )
    return result


def generate_session_title(
    transcript_snippet: str,
    app_name: str | None = None,
    model: str = "gemini",
) -> str | None:
    """Generate a short descriptive title (3-7 words) for a session.

    Returns the title string or None on failure.
    """
    if not transcript_snippet.strip():
        return None

    context = app_name or "meeting"
    prompt = (
        f"Given this transcript snippet from a {context}, "
        "generate a short descriptive title (3-7 words). "
        "Respond in the SAME LANGUAGE as the transcript. "
        "Respond with ONLY the title, no quotes or extra text.\n\n"
        f"Transcript:\n{transcript_snippet}"
    )

    provider, model_id = resolve_provider_and_model(model)
    if provider in ("local", "gemini", "claude") and not model_id:
        if provider == "local":
            model_id = recommend_model()
        elif provider == "gemini":
            model_id = os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        else:
            model_id = os.getenv("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL
    if provider == "local":
        if not model_id:
            return None
        title = _call_llm_local(
            prompt, model_id, max_tokens=60, enable_thinking=False,
        )
    elif provider == "gemini":
        gemini_model: str = (
            model_id or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        )
        title = _call_llm_gemini(prompt, gemini_model)
    elif provider == "claude":
        claude_model: str = (
            model_id or os.getenv("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL
        )
        title = _call_llm_claude(prompt, claude_model)
    else:
        return None

    if title:
        title = title.strip().strip('"').strip("'").strip()
        return title[:60] if title else None
    return None


def _call_llm_gemini(prompt: str, model_id: str) -> str | None:
    try:
        from google import genai  # noqa: F401
    except ImportError:
        logger.error("google-genai not installed")
        return None
    if not os.getenv("GEMINI_API_KEY"):
        return None
    try:
        return _gemini_generate_text(model_id, prompt)
    except ValueError as e:
        logger.error("Gemini call failed: %s", e)
        return None
    except TimeoutError as e:
        logger.error("Gemini call timed out: %s", e)
        return None
    except Exception as e:
        logger.error("Gemini call failed: %s", e, exc_info=True)
        return None


def _call_llm_claude(prompt: str, model_id: str, max_tokens: int = 100) -> str | None:
    try:
        from anthropic import Anthropic  # noqa: F401
    except ImportError:
        logger.error("anthropic not installed")
        return None
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        return _claude_generate_text(model_id, prompt, max_tokens=max_tokens)
    except ValueError as e:
        logger.error("Claude call failed: %s", e)
        return None
    except TimeoutError as e:
        logger.error("Claude call timed out: %s", e)
        return None
    except Exception as e:
        logger.error("Claude call failed: %s", e, exc_info=True)
        return None


def _build_enhance_prompt(text: str, preserve_placeholders: bool = False) -> str:
    """Meta-prompt: ask the model to refine a prompt used for transcript notes."""
    if preserve_placeholders:
        target = (
            "Improve the SYSTEM PROMPT below. It is a reusable template that wraps "
            "a transcript and a task instruction before an AI writes notes."
        )
        placeholder_rule = (
            "- It MUST keep the literal placeholders {transcript} and {prompt} "
            "exactly as written, including the curly braces. Do not rename, remove, "
            "translate, or duplicate them.\n"
        )
        tag = "system_prompt"
    else:
        target = (
            "Improve the INSTRUCTION below so that, when applied to a meeting or "
            "call transcript, an AI produces clearer, more useful notes."
        )
        placeholder_rule = ""
        tag = "instruction"

    return (
        f"You are a prompt engineer. {target}\n\n"
        "Requirements:\n"
        "- Preserve the author's intent, and respond in the SAME LANGUAGE as the "
        "input.\n"
        "- Make it specific about scope, desired output format, and level of detail.\n"
        f"{placeholder_rule}"
        "- Do not answer or perform it; only rewrite it.\n"
        f"- Return ONLY the improved {tag.replace('_', ' ')} text — no preamble, "
        "quotes, or explanation.\n\n"
        f"<{tag}>\n"
        f"{text}\n"
        f"</{tag}>"
    )


def enhance_prompt(
    text: str, model: str = "auto", preserve_placeholders: bool = False
) -> str | None:
    """Rewrite a user's prompt into a sharper version via the LLM.

    When ``preserve_placeholders`` is set, the result is only returned if it
    still contains the required ``{transcript}`` and ``{prompt}`` placeholders.
    """
    if not text or not text.strip():
        return None

    meta_prompt = _build_enhance_prompt(text.strip(), preserve_placeholders)
    provider, model_id = resolve_provider_and_model(model)
    if provider in ("local", "gemini", "claude") and not model_id:
        if provider == "local":
            model_id = recommend_model()
        elif provider == "gemini":
            model_id = os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        else:
            model_id = os.getenv("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL
    if provider == "local":
        if not model_id:
            return None
        result = _call_llm_local(
            meta_prompt, model_id, max_tokens=600, enable_thinking=False
        )
    elif provider == "gemini":
        gemini_model: str = (
            model_id or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        )
        result = _call_llm_gemini(meta_prompt, gemini_model)
    elif provider == "claude":
        claude_model: str = (
            model_id or os.getenv("ANTHROPIC_MODEL") or DEFAULT_CLAUDE_MODEL
        )
        result = _call_llm_claude(meta_prompt, claude_model, max_tokens=600)
    else:
        return None
    if not result:
        return None
    result = result.strip().strip('"').strip("'").strip()
    if not result:
        return None
    if preserve_placeholders and (
        "{transcript}" not in result or "{prompt}" not in result
    ):
        logger.debug("Enhanced system prompt lost a placeholder; discarding")
        return None
    return result


def list_available_models() -> dict[str, Any]:
    """Fetch available model IDs from all configured providers.

    Result is cached for ``_MODELS_CACHE_TTL`` seconds so the dashboard
    does not re-probe remote APIs on every poll cycle.
    The cache is guarded by ``_models_cache_lock``; the slow network probe
    runs outside the lock so concurrent callers don't pile up.
    """
    global _models_cache, _models_cache_time
    now = time.monotonic()
    with _models_cache_lock:
        if _models_cache is not None and (now - _models_cache_time) < _MODELS_CACHE_TTL:
            return _models_cache
    # Slow network probe runs outside the lock; last writer wins.
    result = _list_available_models_uncached()
    with _models_cache_lock:
        _models_cache = result
        _models_cache_time = time.monotonic()
    return result


def _list_available_models_uncached() -> dict[str, Any]:
    """Inner implementation that always probes all providers."""
    models: dict[str, list[str]] = {}

    # Local models — no network call needed.
    local_models = [repo for _, repo in LOCAL_MODEL_PRESETS]
    mlx_available = False
    try:
        import mlx_lm as _  # noqa: F401

        mlx_available = True
    except ImportError:
        pass

    if mlx_available:
        models["local"] = local_models

    # Remote models — only probe when key is present.
    if os.getenv("GEMINI_API_KEY", "").strip():
        models["gemini"] = _list_gemini_models()

    if os.getenv("ANTHROPIC_API_KEY", "").strip():
        models["claude"] = _list_claude_models()

    # Recommendation and availability
    recommended = recommend_model() if mlx_available else None
    ai_available = bool(models)
    reason = None
    if not ai_available:
        reason = (
            "AI features (session naming, summaries) need a local model "
            "(install mlx-lm) or an API key (GEMINI_API_KEY / ANTHROPIC_API_KEY)."
        )

    local_status = {
        repo: {"cached": is_model_cached(repo), "size_bytes": model_cache_size_bytes(repo)}
        for repo in local_models
    }

    return {
        "models": models,
        "recommended": recommended,
        "ai_available": ai_available,
        "ai_unavailable_reason": reason,
        "local_status": local_status,
    }


def _list_gemini_models() -> list[str]:
    try:
        from google import genai  # noqa: F401
    except ImportError:
        logger.warning("google-genai SDK not installed")
        return [DEFAULT_GEMINI_MODEL]

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return [DEFAULT_GEMINI_MODEL]

    def _call() -> list[str]:
        client = _make_gemini_client(api_key)
        models: list[str] = []
        for model in client.models.list():
            name = model.name
            if name.startswith("models/"):
                name = name[7:]
            if "gemini" in name:
                models.append(name)
        return sorted(models) if models else [DEFAULT_GEMINI_MODEL]

    try:
        return _call_with_timeout(_call, LLM_TIMEOUT_SECONDS)
    except TimeoutError:
        logger.warning("Timed out listing Gemini models — check connectivity")
        return [DEFAULT_GEMINI_MODEL]
    except Exception as e:
        logger.warning("Failed to list Gemini models (check GEMINI_API_KEY): %s", e)
        return [DEFAULT_GEMINI_MODEL]


def _list_claude_models() -> list[str]:
    try:
        from anthropic import Anthropic  # noqa: F401
    except ImportError:
        logger.warning("anthropic SDK not installed")
        return [DEFAULT_CLAUDE_MODEL]

    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        return [DEFAULT_CLAUDE_MODEL]

    def _call() -> list[str]:
        client = _make_claude_client(api_key)
        if not hasattr(client, "models"):
            return [DEFAULT_CLAUDE_MODEL]
        response = client.models.list(limit=100)
        models = [m.id for m in response.data if m.id.startswith("claude")]
        return sorted(models) if models else [DEFAULT_CLAUDE_MODEL]

    try:
        return _call_with_timeout(_call, LLM_TIMEOUT_SECONDS)
    except TimeoutError:
        logger.warning("Timed out listing Claude models — check connectivity")
        return [DEFAULT_CLAUDE_MODEL]
    except Exception as e:
        logger.warning("Failed to list Claude models (check ANTHROPIC_API_KEY): %s", e)
        return [DEFAULT_CLAUDE_MODEL]
