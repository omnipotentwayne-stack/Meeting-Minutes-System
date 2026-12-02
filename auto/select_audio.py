"""同一場訪談用多台裝置錄音時，挑出品質最好的一個。

判斷順序：
1. 檔名有「不完整」等字樣的先排除（全部都有就不排除）
2. 長度明顯比最長的短（不到 90%）的排除，避免挑到中途斷掉的錄音
3. 剩下的比「訊噪比」：說話時的音量和背景噪音差越多越清楚；破音（削波）會扣分
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import settings

SR = 16000


@dataclass
class Quality:
    path: Path
    duration: float = 0.0
    snr_db: float = 0.0
    speech_db: float = -99.0
    clip_ratio: float = 0.0
    bitrate: int = 0
    sample_rate: int = 0
    excluded: str = ""          # 排除原因（空白表示候選）
    score: float = float("-inf")
    error: str = ""


def _probe(path: Path) -> tuple[float, int, int]:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,bit_rate:format=duration,bit_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    st = (d.get("streams") or [{}])[0]
    fm = d.get("format") or {}
    dur = float(fm.get("duration") or 0)
    br = int(st.get("bit_rate") or fm.get("bit_rate") or 0)
    return dur, br, int(st.get("sample_rate") or 0)


def _decode(path: Path) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn",
                          "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def measure(audio: np.ndarray) -> tuple[float, float, float]:
    """回傳（訊噪比 dB, 說話音量 dB, 削波比例）。以 50ms 音框的音量分布估計。"""
    n = int(SR * 0.05)
    frames = audio[: len(audio) // n * n].reshape(-1, n) if len(audio) >= n else audio.reshape(1, -1)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    db = db[db > -100]  # 去掉完全靜音（例如錄音開頭補零）
    if len(db) == 0:
        return 0.0, -99.0, 0.0
    noise, speech = np.percentile(db, 10), np.percentile(db, 95)
    clip = float(np.mean(np.abs(audio) >= 0.99)) if len(audio) else 0.0
    return float(speech - noise), float(speech), clip


def analyze(path: Path) -> Quality:
    q = Quality(path)
    try:
        q.duration, q.bitrate, q.sample_rate = _probe(path)
        audio = _decode(path)
        if q.duration <= 0:
            q.duration = len(audio) / SR
        q.snr_db, q.speech_db, q.clip_ratio = measure(audio)
    except Exception as e:  # 壞檔或無法解碼
        q.error = str(e)[:200]
    return q


def choose(qs: list[Quality]) -> tuple[Quality, str]:
    """挑出最佳錄音，並回傳一段說明（寫進處理紀錄）。"""
    if not qs:
        raise ValueError("沒有錄音檔")
    for q in qs:
        if q.error:
            q.excluded = "無法讀取"
        elif q.duration < 1:
            q.excluded = "長度過短"
    ok = [q for q in qs if not q.excluded]
    if not ok:
        raise ValueError("所有錄音都無法讀取")

    named = [q for q in ok if any(w in q.path.name.lower() for w in settings.EXCLUDE_WORDS)]
    if len(named) < len(ok):
        for q in named:
            q.excluded = "檔名標示不完整"
        ok = [q for q in ok if q not in named]

    longest = max(q.duration for q in ok)
    for q in ok:
        if q.duration < 0.9 * longest:
            q.excluded = f"比最長的錄音短 {longest - q.duration:.0f} 秒，可能不完整"
    ok = [q for q in ok if not q.excluded]

    for q in ok:
        # 削波 1% 約扣 3 dB；位元率只當同分時的參考
        q.score = q.snr_db - 300 * q.clip_ratio + min(q.bitrate, 320_000) / 1e6
    best = max(ok, key=lambda q: q.score)

    lines = ["錄音選擇："]
    for q in sorted(qs, key=lambda q: q.score, reverse=True):
        mark = "✅ 採用" if q is best else (f"✖ {q.excluded}" if q.excluded else "　 備選")
        info = (f"長度 {q.duration / 60:.1f} 分、訊噪比 {q.snr_db:.1f} dB、"
                f"破音 {q.clip_ratio * 100:.2f}%、{q.bitrate // 1000} kbps") if not q.error else q.error
        lines.append(f"  {mark}  {q.path}（{info}）")
    return best, "\n".join(lines)
