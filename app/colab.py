"""Google Colab 用的高階流程：處理錄音、存到雲端硬碟、講者試聽與改名。"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from . import export, pipeline, summarize
from .pipeline import SR, Transcript, fmt_ts


class Progress:
    def __init__(self):
        self.stage, self.last, self.t0 = None, 0.0, time.time()

    def __call__(self, stage, p):
        now = time.time()
        if stage != self.stage:
            if self.stage:
                print()
            self.stage, self.last = stage, 0
        elif now - self.last < 2 and p < 1:
            return
        self.last = now
        el = int(now - self.t0)
        print(f"\r  ⏳ {stage}  {p:4.0%}   （已經過 {el // 60} 分 {el % 60:02d} 秒）", end="", flush=True)


def safe_name(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", s).strip("_")[:60] or "會議"


def data_file(audio_path) -> Path:
    """處理資料（逐字稿＋會議資訊）存在錄音旁邊，供之後改講者姓名使用。"""
    a = Path(audio_path)
    return a.with_name(f"{a.stem}_處理資料.json")


def save_outputs(audio_path, tr: Transcript, meta: dict, minutes: str | None) -> Path:
    """所有結果都存到錄音檔所在的同一個資料夾。"""
    outdir = Path(audio_path).parent
    title = safe_name(meta["title"])
    data_file(audio_path).write_text(json.dumps(
        {"meta": meta, "transcript": tr.to_dict(), "minutes": minutes},
        ensure_ascii=False, indent=1), "utf-8")
    (outdir / f"{title}_逐字稿.txt").write_text(export.to_txt(tr), "utf-8")
    (outdir / f"{title}_逐字稿.srt").write_text(export.to_srt(tr), "utf-8")
    export.transcript_docx(tr, meta["title"], str(outdir / f"{title}_逐字稿.docx"))
    if minutes:
        (outdir / f"{title}_會議記錄.md").write_text(minutes, "utf-8")
        export.md_to_docx(minutes, str(outdir / f"{title}_會議記錄.docx"))
    return outdir


def output_files(audio_path, meta) -> list[Path]:
    outdir, title = Path(audio_path).parent, safe_name(meta["title"])
    return [p for p in (outdir / f"{title}_會議記錄.docx", outdir / f"{title}_逐字稿.docx") if p.exists()]


def _progress_files(audio_path):
    a = Path(audio_path)
    return a.with_name(f"{a.stem}_處理進度.json"), a.with_name(f"{a.stem}_摘要進度.json")


def _fmt_dur(sec):
    m, s = divmod(int(sec), 60)
    return f"{m} 分 {s:02d} 秒" if m else f"{s} 秒"


def process(audio_path: str, meta: dict, make_summary=True, restart=False):
    """處理錄音。中斷後再執行會自動從上次進度繼續；restart=True 則從頭開始。"""
    ckpt, scache = _progress_files(audio_path)
    if restart:
        for f in (ckpt, scache, data_file(audio_path)):
            f.unlink(missing_ok=True)
    prog = Progress()
    timings = {}
    t_all = time.time()
    print(f"🎧 錄音：{Path(audio_path).name}")

    prev = None
    if data_file(audio_path).exists():
        prev = json.loads(data_file(audio_path).read_text("utf-8"))
    if prev and prev.get("transcript"):
        tr = Transcript.from_dict(prev["transcript"])
        meta = {**prev["meta"], **{k: v for k, v in meta.items() if v}}
        print("  ↪ 已有逐字稿，略過語音辨識（如要重新辨識，請勾選「從頭重新處理」）")
        if prev.get("minutes") and make_summary:
            print("  ↪ 已有會議記錄。如要重寫會議記錄，請用步驟 4 勾選「重新產生會議記錄」")
            return tr, prev["minutes"], meta
    else:
        dev = pipeline.asr_device()
        print(f"  語音辨識使用：{'GPU ⚡' if dev == 'cuda' else 'CPU（較慢）'}")
        tr = pipeline.run(audio_path, meta.get("num_speakers"), meta.get("hotwords", ""), prog,
                          checkpoint=str(ckpt), timings=timings)
        print(f"\n✅ 逐字稿完成：{len(tr.utterances)} 段發言，"
              f"{len({u.speaker for u in tr.utterances})} 位講者，音檔長 {fmt_ts(tr.duration)}")
    meta = {**meta, "audio_path": str(audio_path)}
    outdir = save_outputs(audio_path, tr, meta, None)  # 先存逐字稿，避免摘要階段中斷而全部遺失
    ckpt.unlink(missing_ok=True)
    minutes = None
    if make_summary:
        pipeline.unload_asr()  # 讓出 GPU 記憶體
        print("📝 產生會議記錄（第一次會下載摘要模型，約 1～3 分鐘）")
        t = time.time()
        minutes = summarize.make_minutes(tr, meta, prog, cache=str(scache))
        timings["會議記錄"] = time.time() - t
        print("\n✅ 會議記錄完成")
        save_outputs(audio_path, tr, meta, minutes)
        scache.unlink(missing_ok=True)
    print(f"📁 結果已存到錄音所在的資料夾：{outdir}")
    if timings:
        detail = "、".join(f"{k} {_fmt_dur(v)}" for k, v in timings.items())
        print(f"⏱️ 耗時：{detail}（總計 {_fmt_dur(time.time() - t_all)}，音檔長 {fmt_ts(tr.duration)}）")
    return tr, minutes, meta


def load(audio_path):
    f = data_file(audio_path)
    if not f.exists():
        raise FileNotFoundError(f"這個錄音還沒處理過（找不到 {f.name}），請先執行步驟 3")
    d = json.loads(f.read_text("utf-8"))
    return Transcript.from_dict(d["transcript"]), d["meta"], d.get("minutes")


def speakers(tr: Transcript) -> list[str]:
    seen = []
    for u in tr.utterances:
        if u.speaker not in seen:
            seen.append(u.speaker)
    return seen


def preview_speakers(tr: Transcript, audio_path: str, seconds=8):
    """每位講者顯示一段發言文字與可播放的原音，方便辨認是誰。"""
    from IPython.display import Audio, Markdown, display
    try:
        audio = pipeline.load_audio(audio_path)
    except Exception:
        audio = None
    for s in speakers(tr):
        utts = [u for u in tr.utterances if u.speaker == s]
        u = max(utts[:10], key=lambda x: x.end - x.start)  # 取較長的一段，較好辨認
        total = sum(x.end - x.start for x in utts)
        display(Markdown(f"**{s}**（共發言 {fmt_ts(total)}）　`{fmt_ts(u.start)}`　{u.text[:80]}"))
        if audio is not None:
            a, b = int(u.start * SR), int(min(u.end, u.start + seconds) * SR)
            display(Audio(audio[a:b], rate=SR))


def rename(audio_path, mapping: dict[str, str], regenerate=False):
    tr, meta, minutes = load(audio_path)
    mp = {k: v.strip() for k, v in mapping.items() if v and v.strip() and v.strip() != k}
    for u in tr.utterances:
        u.speaker = mp.get(u.speaker, u.speaker)
    if regenerate:
        print("📝 重新產生會議記錄…")
        minutes = summarize.make_minutes(tr, meta, Progress(), cache=str(_progress_files(audio_path)[1]))
        _progress_files(audio_path)[1].unlink(missing_ok=True)
        print()
    elif minutes and mp:
        pat = re.compile("|".join(re.escape(k) + r"(?!\d)" for k in sorted(mp, key=len, reverse=True)))
        minutes = pat.sub(lambda m: mp[m.group(0)], minutes)
    outdir = save_outputs(audio_path, tr, meta, minutes)
    print(f"✅ 已更新：{outdir}")
    return tr, minutes, meta


AUDIO_EXT = (".mp3", ".m4a", ".wav", ".mp4", ".aac", ".flac", ".ogg", ".opus", ".webm",
             ".wma", ".mov", ".amr", ".3gp", ".m4v", ".mkv")


class FileBrowser:
    """在筆記本中瀏覽 Google 雲端硬碟，點選錄音檔。"""

    def __init__(self, root: str, start: str | None = None, on_select=None):
        import ipywidgets as w
        self.root = Path(root)
        self.cwd = Path(start) if start and Path(start).is_dir() else self.root
        self.selected: Path | None = None
        self.on_select = on_select
        self.path_lbl = w.HTML()
        self.listing = w.Select(rows=14, layout=w.Layout(width="100%"))
        self.listing.observe(self._changed, names="value")
        self.up_btn = w.Button(description="⬆ 上一層", layout=w.Layout(width="110px"))
        self.up_btn.on_click(lambda _: self._go(self.cwd.parent))
        self.refresh_btn = w.Button(description="🔄 重新整理", layout=w.Layout(width="120px"))
        self.refresh_btn.on_click(lambda _: self._go(self.cwd))
        self.status = w.HTML()
        self.box = w.VBox([w.HBox([self.up_btn, self.refresh_btn, self.path_lbl]),
                           self.listing, self.status])
        self._go(self.cwd)

    def _rel(self, p: Path) -> str:
        r = str(p).replace(str(self.root), "我的雲端硬碟", 1)
        return r

    def _go(self, d: Path):
        if self.root not in [d, *d.parents]:
            d = self.root
        self.cwd = d
        self.up_btn.disabled = d == self.root
        try:
            items = sorted(d.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as e:
            self.status.value = f"<span style='color:#c0392b'>無法讀取資料夾：{e}</span>"
            items = []
        opts = []
        for p in items:
            if p.name.startswith("."):
                continue
            if p.is_dir():
                opts.append((f"📁 {p.name}", str(p)))
            elif p.suffix.lower() in AUDIO_EXT:
                done = (" ✅已處理" if data_file(p).exists()
                        else " ⏸️處理到一半" if _progress_files(p)[0].exists() else "")
                opts.append((f"🎵 {p.name}{done}", str(p)))
        self.listing.unobserve(self._changed, names="value")
        self.listing.options = opts or [("（此資料夾沒有子資料夾或錄音檔）", "")]
        self.listing.value = None
        self.listing.observe(self._changed, names="value")
        self.path_lbl.value = f"<b style='margin-left:8px'>📂 {self._rel(d)}</b>"

    def _changed(self, ch):
        v = ch["new"]
        if not v:
            return
        p = Path(v)
        if p.is_dir():
            self._go(p)
        else:
            self.selected = p
            self.status.value = (f"<div style='padding:6px 10px;background:#e8f5e9;color:#1b5e20;"
                                 f"border-radius:6px'>✅ 已選擇：<b>{self._rel(p)}</b><br>"
                                 f"結果會存到同一個資料夾。請繼續執行下一個步驟。</div>")
            if self.on_select:
                self.on_select(p)
