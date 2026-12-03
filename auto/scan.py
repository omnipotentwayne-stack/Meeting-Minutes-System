"""找出還沒處理的訪談資料夾。

用法（GitHub Actions）：python -m auto.scan --github-output
只在紀錄中印出資料夾編號，不印受訪者姓名（公開 repo 的執行紀錄任何人都看得到）。
"""
from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import PurePosixPath

from . import drive, settings

_NUM = re.compile(r"^\s*(\d+)")


@dataclass
class Job:
    folder: str                 # 資料夾名稱，例如「10王小明_某公司經理」
    number: int
    audio: list[dict] = field(default_factory=list)  # rclone lsjson 項目（Path 為相對路徑）
    failures: int = 0           # 之前失敗過幾次
    # 只補產生會議記錄：逐字稿已完成、但會議記錄先前失敗（例如 GPU 記憶體不足）時使用
    minutes_only: bool = False
    data: list[dict] = field(default_factory=list)   # 「*_處理資料.json」項目

    @property
    def title(self) -> str:
        """會議名稱：去掉開頭編號，例如「王小明_某公司經理」。"""
        t = re.sub(r"\s*_\s*", "_", _NUM.sub("", self.folder)).strip(" _-")
        return t or self.folder

    @property
    def hotwords(self) -> str:
        words = [w for w in re.split(r"[_\s,，、]+", self.title) if w]
        if settings.HOTWORDS:
            words += [w.strip() for w in settings.HOTWORDS.split(",") if w.strip()]
        return ", ".join(dict.fromkeys(words))


def _parse_time(item: dict) -> datetime | None:
    meta = item.get("Metadata") or {}
    for v in (meta.get("btime"), item.get("ModTime")):
        if v:
            try:
                return datetime.fromisoformat(v.replace("Z", "+00:00"))
            except ValueError:
                pass
    return None


def is_audio(name: str) -> bool:
    return PurePosixPath(name).suffix.lower() in settings.AUDIO_EXT


def is_done(files: list[dict]) -> bool:
    """已有逐字稿、處理資料或成功紀錄，就視為處理過。"""
    for f in files:
        name = f.get("Name", "")
        if is_audio(name):
            continue
        if "逐字稿" in name or name.endswith("_處理資料.json") or name == settings.LOG_NAME:
            return True
    return False


def count_failures(files: list[dict]) -> int:
    return sum(1 for f in files if f.get("Name", "").startswith(settings.FAIL_PREFIX))


def needs_minutes(files: list[dict]) -> bool:
    """自動處理過、逐字稿已完成，但會議記錄沒有產生（之前在會議記錄階段失敗）。

    必須同時符合：有「_自動處理失敗_」紀錄、有「_處理資料.json」、沒有成功紀錄、
    沒有任何檔名含「會議記錄」的檔案。手動處理的資料夾沒有自動處理失敗紀錄，不會被選到。
    """
    names = [f.get("Name", "") for f in files]
    return (any(n.startswith(settings.FAIL_PREFIX) for n in names)
            and any(n.endswith("_處理資料.json") for n in names)
            and settings.LOG_NAME not in names
            and not any("會議記錄" in n for n in names))


def classify(folder: str, files: list[dict], now: datetime) -> tuple[str, Job | None]:
    """回傳（狀態, Job）。狀態：pending / minutes / done / gave_up / no_audio / uploading。"""
    m = _NUM.match(folder)
    job = Job(folder, int(m.group(1)) if m else -1)
    if is_done(files):
        if not needs_minutes(files):
            return "done", None
        job.failures = count_failures(files)
        if job.failures >= settings.MAX_RETRIES:
            return "gave_up", None
        job.minutes_only = True
        job.data = [f for f in files if f.get("Name", "").endswith("_處理資料.json")]
        return "minutes", job
    job.failures = count_failures(files)
    if job.failures >= settings.MAX_RETRIES:
        return "gave_up", None
    job.audio = [f for f in files if is_audio(f.get("Name", ""))]
    if not job.audio:
        return "no_audio", None
    times = [t for t in (_parse_time(f) for f in job.audio) if t]
    if times and now - max(times) < timedelta(minutes=settings.SETTLE_MINUTES):
        return "uploading", None
    return "pending", job


def find_pending(now: datetime | None = None, verbose=True) -> list[Job]:
    now = now or datetime.now(timezone.utc)
    jobs = []
    dirs = sorted(drive.list_dirs(), key=lambda d: d["Name"])
    for d in dirs:
        m = _NUM.match(d["Name"])
        if not m or int(m.group(1)) < settings.START_NUMBER:
            continue
        status, job = classify(d["Name"], drive.list_files(d["Name"]), now)
        if verbose:
            label = {"pending": "待處理", "done": "已處理", "no_audio": "還沒有錄音",
                     "minutes": "逐字稿已完成，待補產生會議記錄",
                     "uploading": "錄音剛上傳，下次再處理",
                     "gave_up": f"已失敗 {settings.MAX_RETRIES} 次，暫停自動重試"}[status]
            print(f"  第 {int(m.group(1)):02d} 號：{label}")
        if job:
            jobs.append(job)
    return sorted(jobs, key=lambda j: j.number)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--github-output", action="store_true")
    a = ap.parse_args()
    print(f"🔍 檢查編號 {settings.START_NUMBER} 以上的訪談資料夾…")
    jobs = find_pending()
    print(f"共 {len(jobs)} 個待處理")
    if a.github_output and os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"pending={len(jobs)}\n")


if __name__ == "__main__":
    main()
