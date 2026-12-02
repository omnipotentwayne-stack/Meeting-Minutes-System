"""以 rclone 讀寫 Google 雲端硬碟（使用者本人的授權，不需要每次重新登入）。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from . import settings


def _rclone(*args: str, capture=True) -> str:
    cmd = ["rclone", *args]
    if settings.RCLONE_CONFIG:
        cmd += ["--config", settings.RCLONE_CONFIG]
    r = subprocess.run(cmd, capture_output=capture, text=True)
    if r.returncode != 0:
        # 錯誤訊息可能含資料夾名稱，只保留最後一行避免洩漏過多資訊
        err = (r.stderr or "").strip().splitlines()[-1:] if capture else []
        raise RuntimeError(f"rclone {args[0]} 失敗：{' '.join(err)}")
    return r.stdout if capture else ""


def _remote(*parts: str) -> str:
    path = "/".join(p.strip("/") for p in parts if p)
    return settings.REMOTE + path


def list_dirs() -> list[dict]:
    """「錄音/逐字稿」底下的子資料夾。"""
    return json.loads(_rclone("lsjson", _remote(), "--dirs-only") or "[]")


def list_files(folder: str) -> list[dict]:
    """資料夾內所有檔案（含子資料夾，最多 3 層），附建立時間等 metadata。"""
    out = _rclone("lsjson", _remote(folder), "-R", "--files-only", "-M", "--max-depth", "3")
    return json.loads(out or "[]")


def download(folder: str, rel_path: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    _rclone("copyto", _remote(folder, rel_path), str(dest))
    return dest


def upload(local: Path, folder: str, name: str | None = None) -> None:
    _rclone("copyto", str(local), _remote(folder, name or local.name))
