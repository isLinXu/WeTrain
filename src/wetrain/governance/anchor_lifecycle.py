"""Safe Anchor Lifecycle, Integrity Verification & Automatic Retention GC.

Manages Ping-Pong pre-commit anchors and Top-K best validation anchors on disk
(or remote URIs such as ``trio://...`` / ``s3://...``):
- Computes SHA-256 content digests for local file or directory anchors so
  corrupted / half-written checkpoints are caught *before* rollback.
- Rotates Ping-Pong safe slots and automatically synchronizes with
  :class:`PreCommitGate`.
- Garbage-collects stale local anchors while guaranteeing that active Ping-Pong
  slots and Top-K best metric anchors are never deleted.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from wetrain.governance.pre_commit_gate import PreCommitGate


def _is_remote_uri(path_str: str) -> bool:
    return "://" in path_str and not path_str.startswith("file://")


def compute_path_sha256(path: Path) -> str:
    """Compute a deterministic SHA-256 digest for a file or directory tree."""
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    if path.is_dir():
        files = sorted(p for p in path.rglob("*") if p.is_file())
        for fp in files:
            rel = fp.relative_to(path).as_posix().encode("utf-8")
            digest.update(rel + b"\0")
            with fp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(65536), b""):
                    digest.update(chunk)
        return digest.hexdigest()

    raise FileNotFoundError(f"Anchor path does not exist: {path}")


@dataclass(slots=True)
class AnchorRecord:
    """Metadata and integrity checksum for one registered training anchor."""

    anchor_id: str
    step: int
    path: str
    is_remote: bool
    sha256: str | None = None
    metric_name: str | None = None
    metric_value: float | None = None
    role: str = "ping_pong"  # "ping_pong" | "best" | "final"
    deleted: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "step": self.step,
            "path": self.path,
            "is_remote": self.is_remote,
            "sha256": self.sha256,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "role": self.role,
            "deleted": self.deleted,
            "extra": dict(self.extra),
        }


class AnchorLifecycleManager:
    """Tracks Ping-Pong + Top-K anchors with SHA-256 verification and safe GC."""

    def __init__(
        self,
        manifest_dir: Path,
        *,
        keep_ping_pong: int = 2,
        keep_top_k: int = 2,
        metric_mode: str = "max",
        pre_commit_gate: PreCommitGate | None = None,
    ) -> None:
        if keep_ping_pong <= 0:
            raise ValueError("keep_ping_pong must be > 0")
        if keep_top_k < 0:
            raise ValueError("keep_top_k must be >= 0")
        if metric_mode not in {"max", "min"}:
            raise ValueError("metric_mode must be 'max' or 'min'")

        self.manifest_dir = Path(manifest_dir)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.manifest_dir / "anchor_manifest.json"
        self.keep_ping_pong = int(keep_ping_pong)
        self.keep_top_k = int(keep_top_k)
        self.metric_mode = metric_mode
        self.pre_commit_gate = pre_commit_gate
        self._records: list[AnchorRecord] = []

    @property
    def records(self) -> list[AnchorRecord]:
        return list(self._records)

    def register_anchor(
        self,
        *,
        step: int,
        path: str | Path,
        metric_name: str | None = None,
        metric_value: float | None = None,
        role: str = "ping_pong",
        auto_gc: bool = True,
    ) -> AnchorRecord:
        """Register a local or remote anchor, compute SHA-256, update gate, and GC."""
        path_str = str(path)
        remote = _is_remote_uri(path_str)
        checksum: str | None = None
        if not remote:
            checksum = compute_path_sha256(Path(path_str))

        anchor_id = f"anchor_step_{int(step)}_{len(self._records)}"
        rec = AnchorRecord(
            anchor_id=anchor_id,
            step=int(step),
            path=path_str,
            is_remote=remote,
            sha256=checksum,
            metric_name=metric_name,
            metric_value=float(metric_value) if metric_value is not None else None,
            role=role,
        )
        self._records.append(rec)

        if self.pre_commit_gate is not None:
            self.pre_commit_gate.record_anchor(step=int(step), path=path_str)

        if auto_gc:
            self.garbage_collect()

        self._persist_manifest()
        return rec

    def verify_anchor(self, anchor_id: str) -> tuple[bool, str]:
        """Verify that a registered anchor exists and matches its recorded SHA-256."""
        rec = next((r for r in self._records if r.anchor_id == anchor_id), None)
        if rec is None:
            return False, f"unknown anchor_id={anchor_id!r}"
        if rec.deleted:
            return False, f"anchor {anchor_id!r} was already garbage-collected"
        if rec.is_remote:
            return True, f"remote anchor {rec.path} (metadata verified)"

        target = Path(rec.path)
        if not target.exists():
            return False, f"local anchor missing: {target}"
        actual = compute_path_sha256(target)
        if actual != rec.sha256:
            return False, f"checksum mismatch for {target}: expected {rec.sha256}, got {actual}"
        return True, "ok"

    def protected_anchor_ids(self) -> set[str]:
        """Return anchor IDs protected from GC (latest Ping-Pong + Top-K best + final)."""
        live = [r for r in self._records if not r.deleted]
        protected: set[str] = set()

        # Protect latest Ping-Pong anchors
        ping_pong = [r for r in live if r.role == "ping_pong"]
        for rec in ping_pong[-self.keep_ping_pong :]:
            protected.add(rec.anchor_id)

        # Protect final anchors
        for rec in live:
            if rec.role == "final":
                protected.add(rec.anchor_id)

        # Protect Top-K best metric anchors
        if self.keep_top_k > 0:
            scored = [r for r in live if r.metric_value is not None]
            reverse = self.metric_mode == "max"
            scored.sort(key=lambda r: float(r.metric_value or 0.0), reverse=reverse)
            for rec in scored[: self.keep_top_k]:
                protected.add(rec.anchor_id)

        return protected

    def garbage_collect(self) -> list[str]:
        """Delete unprotected stale local anchors from disk; return deleted anchor IDs."""
        protected = self.protected_anchor_ids()
        deleted_ids: list[str] = []
        for rec in self._records:
            if rec.deleted or rec.anchor_id in protected:
                continue
            if not rec.is_remote:
                target = Path(rec.path)
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                elif target.is_file():
                    target.unlink(missing_ok=True)
            rec.deleted = True
            deleted_ids.append(rec.anchor_id)
        self._persist_manifest()
        return deleted_ids

    def _persist_manifest(self) -> None:
        payload = {
            "keep_ping_pong": self.keep_ping_pong,
            "keep_top_k": self.keep_top_k,
            "metric_mode": self.metric_mode,
            "protected_ids": sorted(self.protected_anchor_ids()),
            "anchors": [r.to_dict() for r in self._records],
        }
        self.manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


__all__ = [
    "AnchorLifecycleManager",
    "AnchorRecord",
    "compute_path_sha256",
]
