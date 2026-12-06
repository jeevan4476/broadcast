"""Frozen Python reference adapter.

Replays the numbers captured in ``bench/reference/python_reference.json``
(the final live Python run before the Python backend was removed).
Never imports ``nv_broadcast`` and never spawns a Python subprocess.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from bench.adapters.base import TargetAdapter
from bench.metrics.audio_metrics import AudioScenario

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_REFERENCE = REPO_ROOT / "bench" / "reference" / "python_reference.json"


class PythonReferenceAdapter(TargetAdapter):
    name = "python"
    display_name = "Python (frozen)"

    def __init__(self, reference_path: Path | str | None = None, repo_root: Path | None = None) -> None:
        if reference_path is None:
            if repo_root is not None:
                reference_path = repo_root / "bench" / "reference" / "python_reference.json"
            else:
                reference_path = DEFAULT_REFERENCE
        self.reference_path = Path(reference_path)
        if not self.reference_path.is_absolute() and repo_root is not None:
            candidate = repo_root / self.reference_path
            if candidate.is_file():
                self.reference_path = candidate
        if not self.reference_path.is_file():
            raise FileNotFoundError(
                f"Frozen Python reference not found: {self.reference_path} "
                "(expected python_reference.json; capture it from the final Python run, see bench/reference/README.md)"
            )
        try:
            self._data: dict[str, Any] = json.loads(self.reference_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Frozen Python reference {self.reference_path} is not valid JSON: {exc}") from exc
        self._meta: dict[str, Any] = self._data.get("meta", {}) or {}
        self._caps: dict[str, Any] = ((self._data.get("target_capabilities") or {}).get("python") or {})
        self._suites: dict[str, Any] = self._data.get("suites") or {}

    @property
    def captured_at(self) -> str:
        return str(self._meta.get("captured_at") or "unknown")

    def capabilities(self) -> dict[str, Any]:
        caps = copy.deepcopy(self._caps)
        caps.setdefault("target", "python")
        caps["frozen"] = True
        caps["captured_at"] = self.captured_at
        caps["reference_path"] = str(self.reference_path.name)
        caps.setdefault(
            "capabilities",
            {
                "audio_quality": True,
                "audio_latency": True,
                "memory": True,
                "video": True,
                "api_cli": True,
                "system_impact": True,
                "reliability": True,
            },
        )
        return caps

    def _suite(self, name: str) -> dict[str, Any]:
        raw = self._suites.get(name)
        if not isinstance(raw, dict):
            return {"status": "unavailable", "frozen": True, "captured_at": self.captured_at, "error": f"suite {name} not in frozen reference"}
        out = copy.deepcopy(raw)
        out["frozen"] = True
        out["captured_at"] = self.captured_at
        return out

    def run_audio_quality(self, scenarios: list[AudioScenario], out_dir: Path, profile: str = "quick") -> dict[str, Any]:
        return self._suite("audio_quality")

    def run_audio_latency(self, profile: str = "quick", frames: int | None = None) -> dict[str, Any]:
        return self._suite("audio_latency")

    def run_memory(
        self, profile: str = "quick", soak_sec: int = 0, include_audio_memory: bool = False
    ) -> dict[str, Any]:
        return self._suite("memory")

    def run_video(self, profile: str = "quick", out_dir: Path | None = None, live_camera: bool = False) -> dict[str, Any]:
        return self._suite("video")

    def run_api_cli(self, profile: str = "quick") -> dict[str, Any]:
        return self._suite("api_cli")

    def run_system_impact(self, profile: str = "quick", window_sec: float | None = None) -> dict[str, Any]:
        return self._suite("system_impact")

    def run_reliability(self, profile: str = "quick") -> dict[str, Any]:
        return self._suite("reliability")
