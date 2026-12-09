import inspect
import os
from typing import Any, Dict, List, Optional

from .distributed import is_main_process


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


class Tracker:
    def __init__(self) -> None:
        self._swanlab = None
        self.enabled = False

    def init(
        self,
        experiment_name: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        group: Optional[str] = None,
        tags: Optional[List[str]] = None,
        job_type: Optional[str] = None,
        project: Optional[str] = None,
    ) -> "Tracker":
        if not _env_flag("SWANLAB", False):
            return self
        if not is_main_process():
            return self
        try:
            import swanlab
        except ImportError:
            print("[swanlab] package not installed, tracking disabled", flush=True)
            return self
        try:
            resolved_name = (
                experiment_name
                or os.environ.get("SWANLAB_EXPERIMENT_NAME")
                or job_type
            )
            run_id = os.environ.get("RUN_ID", "").strip()
            if resolved_name and run_id:
                prefix = f"{run_id}-"
                if not resolved_name.startswith(prefix):
                    resolved_name = f"{prefix}{resolved_name}"
            init_kwargs: Dict[str, Any] = {
                "project": project or os.environ.get("SWANLAB_PROJECT_NAME", "BottleneckMoE"),
                "workspace": os.environ.get("SWANLAB_WORKSPACE") or None,
                "mode": os.environ.get("SWANLAB_MODE", "online"),
                "log_dir": os.environ.get("SWANLAB_LOG_DIR") or None,
                "group": group,
                "tags": tags,
                "job_type": job_type,
                "config": config or {},
            }
            if resolved_name:
                try:
                    params = inspect.signature(swanlab.init).parameters
                except (TypeError, ValueError):
                    params = {}
                if "name" in params:
                    init_kwargs["name"] = resolved_name
                elif "experiment_name" in params:
                    init_kwargs["experiment_name"] = resolved_name
                else:
                    init_kwargs["name"] = resolved_name
            swanlab.init(**init_kwargs)
        except Exception as exc:
            print(f"[swanlab] init failed ({exc!r}), tracking disabled", flush=True)
            return self
        self._swanlab = swanlab
        self.enabled = True
        return self

    def log(self, data: Dict[str, Any], step: Optional[int] = None) -> None:
        if not self.enabled:
            return
        try:
            if step is None:
                self._swanlab.log(data)
            else:
                self._swanlab.log(data, step=step)
        except Exception as exc:
            print(f"[swanlab] log failed ({exc!r})", flush=True)

    def finish(self) -> None:
        if not self.enabled:
            return
        try:
            self._swanlab.finish()
        except Exception as exc:
            print(f"[swanlab] finish failed ({exc!r})", flush=True)
        self.enabled = False


def start_tracking(
    experiment_name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    group: Optional[str] = None,
    tags: Optional[List[str]] = None,
    job_type: Optional[str] = None,
    project: Optional[str] = None,
) -> Tracker:
    tracker = Tracker()
    tracker.init(
        experiment_name=experiment_name,
        config=config,
        group=group,
        tags=tags,
        job_type=job_type,
        project=project,
    )
    return tracker
