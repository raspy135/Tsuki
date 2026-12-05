"""Versioned overlay registry with atomic promotion, instant rollback, and optional BF16 baking."""

from __future__ import annotations

import datetime as _dt
import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any


class OverlayStore:
    """Manages `overlays/<run_id>/` versions and atomic `active.json` + `history` for rollback."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root = Path(root_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "active.json"

    def _read_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"active": None, "history": []}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _write_state(self, state: dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def active_id(self) -> str | None:
        return self._read_state().get("active")

    def active_dir(self) -> Path | None:
        aid = self.active_id()
        return (self.root / aid) if aid else None

    def active_overlay_file(self) -> Path | None:
        d = self.active_dir()
        if d is None:
            return None
        cand = d / "overlay.safetensors"
        if cand.exists():
            return cand
        peft = d / "peft_adapter"
        if peft.exists():
            return peft
        return None

    def new_candidate_dir(self, prefix: str = "") -> tuple[str, Path]:
        stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        run_id = f"{prefix}{stamp}" if prefix else stamp
        cdir = self.root / run_id
        cdir.mkdir(parents=True, exist_ok=True)
        return run_id, cdir

    def write_manifest(self, run_id: str, manifest: dict[str, Any]) -> Path:
        p = self.root / run_id / "manifest.json"
        p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return p

    def promote(self, run_id: str) -> Path:
        target = self.root / run_id
        if not target.exists():
            raise FileNotFoundError(f"Overlay not found: {target}")
        st = self._read_state()
        prev = st.get("active")
        if prev and prev != run_id:
            hist = list(st.get("history") or [])
            hist.append(prev)
            st["history"] = hist[-32:]
        st["active"] = run_id
        st["updated_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        self._write_state(st)
        return target

    def rollback(self) -> str | None:
        st = self._read_state()
        hist = list(st.get("history") or [])
        if not hist:
            st["active"] = None
            self._write_state(st)
            return None
        prev = hist.pop()
        st["active"] = prev
        st["history"] = hist
        st["updated_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
        self._write_state(st)
        return prev

    def list_overlays(self) -> list[dict[str, Any]]:
        active = self.active_id()
        rows: list[dict[str, Any]] = []
        for entry in sorted(self.root.iterdir(), reverse=True):
            if not entry.is_dir():
                continue
            mf = entry / "manifest.json"
            meta = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
            rows.append({
                "id": entry.name,
                "active": entry.name == active,
                "path": str(entry),
                "manifest": meta,
            })
        return rows


def bake_inkling2_overlay(base_model_dir: str | Path, overlay_safetensors: str | Path, dst_dir: str | Path) -> Path:
    """Applies a `~25 MB` Inkling-2 BF16 LoRA overlay into a hardlinked model dir (zero 15 GB expert copy)."""
    import numpy as np
    from safetensors.torch import load_file

    src = Path(base_model_dir).resolve()
    dst = Path(dst_dir).resolve()
    st_name = "model-00001-of-00001.safetensors"
    dst.mkdir(parents=True, exist_ok=True)

    for item in src.iterdir():
        if not item.is_file() or item.name in (st_name, "tide_priors.json"):
            continue
        out_f = dst / item.name
        if out_f.exists():
            out_f.unlink()
        if item.name in ("experts.stide", "mtp.safetensors"):
            os.link(item, out_f)
        else:
            shutil.copyfile(item, out_f)

    dst_st = dst / st_name
    shutil.copyfile(src / st_name, dst_st)

    with dst_st.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    off = 8 + n
    mm = np.memmap(dst_st, np.uint8, "r+")

    tensors = load_file(str(overlay_safetensors))
    keys = sorted({k[:-7] for k in tensors if k.endswith(".lora_A")})
    for st_key in keys:
        t = hdr[st_key]
        assert t["dtype"] == "BF16", (st_key, t["dtype"])
        a_arr = tensors[f"{st_key}.lora_A"].float().numpy().astype(np.float64)
        b_arr = tensors[f"{st_key}.lora_B"].float().numpy().astype(np.float64)
        raw = mm[off + t["data_offsets"][0] : off + t["data_offsets"][1]].view(np.uint16)
        w = (raw.astype(np.uint32) << 16).view(np.float32).reshape(t["shape"]).astype(np.float64)
        merged = (w + (b_arr @ a_arr)).astype(np.float32)
        u32 = np.ascontiguousarray(merged, dtype=np.float32).view(np.uint32).astype(np.uint64)
        bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype(np.uint16).reshape(-1)
        raw[:] = bf16

    mm.flush()
    del mm
    return dst
