"""音訊 → 說話者分離 → 逐字稿（含講者標記）。"""
from __future__ import annotations

import os
import re
import subprocess
import threading
from dataclasses import dataclass, asdict, field
from typing import Callable

import numpy as np
import opencc

from . import config

SR = 16000
_cc = opencc.OpenCC("s2twp")  # 簡→台灣正體（含台灣慣用詞）

# 給 Whisper 的提示詞：引導輸出台灣正體中文與全形標點
BASE_PROMPT = "以下是一場台灣的會議錄音，內容使用繁體中文，夾雜英文專有名詞。"

ProgressFn = Callable[[str, float], None]


@dataclass
class Utterance:
    speaker: str
    start: float
    end: float
    text: str

    def to_dict(self):
        return asdict(self)


@dataclass
class Transcript:
    duration: float
    language: str
    utterances: list[Utterance] = field(default_factory=list)

    def to_dict(self):
        return {"duration": self.duration, "language": self.language,
                "utterances": [u.to_dict() for u in self.utterances]}

    @staticmethod
    def from_dict(d):
        return Transcript(d["duration"], d.get("language", "zh"),
                          [Utterance(**u) for u in d["utterances"]])


def load_audio(path: str) -> np.ndarray:
    """用 ffmpeg 將任何格式（mp3/m4a/wav/mp4…）轉為 16k 單聲道 float32。"""
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le",
           "-ac", "1", "-ar", str(SR), "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32).copy()


# ---------- 模型（延遲載入、全程共用） ----------
_lock = threading.Lock()
_asr = None
_diar = {}
_punct = None


def get_punct():
    global _punct
    with _lock:
        if _punct is None:
            import os
            import sherpa_onnx as so
            if not os.path.exists(config.PUNCT_MODEL):
                return None
            _punct = so.OfflinePunctuation(so.OfflinePunctuationConfig(
                model=so.OfflinePunctuationModelConfig(
                    ct_transformer=config.PUNCT_MODEL, num_threads=config.CPU_THREADS)))
    return _punct


_HAS_PUNCT = re.compile(r"[，。！？、；：,.!?]")


def punctuate(text: str) -> str:
    """Breeze-ASR 常輸出無標點文字；若段落缺標點則用模型補上。"""
    p = get_punct()
    if p is None or len(_HAS_PUNCT.findall(text)) * 25 >= len(text):
        return text
    raw = re.sub(r"\s+(?=[\u4e00-\u9fff])|(?<=[\u4e00-\u9fff])\s+", "", text)
    out = p.add_punctuation(raw)
    return out.replace(",", "，").replace("?", "？").replace("!", "！") if out else text


def preload_cuda12() -> bool:
    """CTranslate2（語音辨識引擎）需要 CUDA 12 的 cuBLAS（libcublas.so.12）。
    新版 Colab 的 PyTorch 改用 CUDA 13，系統中沒有 CUDA 12 版本；
    若已用 pip 安裝 nvidia-cublas-cu12，就在這裡預先載入，兩個版本可以並存。"""
    import ctypes
    import glob
    import site
    try:
        ctypes.CDLL("libcublas.so.12", mode=ctypes.RTLD_GLOBAL)
        return True
    except OSError:
        pass
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        d = os.path.join(sp, "nvidia", "cublas", "lib")
        lt, cb = glob.glob(os.path.join(d, "libcublasLt.so.12*")), glob.glob(os.path.join(d, "libcublas.so.12*"))
        if lt and cb:
            try:
                ctypes.CDLL(lt[0], mode=ctypes.RTLD_GLOBAL)
                ctypes.CDLL(cb[0], mode=ctypes.RTLD_GLOBAL)
                return True
            except OSError:
                pass
    return False


def get_asr():
    global _asr
    with _lock:
        if _asr is None:
            from faster_whisper import WhisperModel
            if config.ASR_DEVICE != "cpu":
                preload_cuda12()
            try:
                _asr = WhisperModel(config.ASR_MODEL, device=config.ASR_DEVICE,
                                    compute_type=config.ASR_COMPUTE,
                                    cpu_threads=config.CPU_THREADS)
            except Exception as e:  # 例如 GPU/CUDA 函式庫不相容 → 改用 CPU
                print(f"[警告] 無法以 {config.ASR_DEVICE}/{config.ASR_COMPUTE} 載入語音模型（{e}），改用 CPU")
                _asr = WhisperModel(config.ASR_MODEL, device="cpu", compute_type="int8",
                                    cpu_threads=config.CPU_THREADS)
    return _asr


def unload_asr():
    """釋放語音模型記憶體（Colab 上讓出 GPU 給摘要模型）。"""
    global _asr
    _asr = None
    import gc
    gc.collect()


def get_diarizer(num_speakers: int | None):
    import sherpa_onnx as so
    key = num_speakers or -1
    with _lock:
        if key not in _diar:
            cfg = so.OfflineSpeakerDiarizationConfig(
                segmentation=so.OfflineSpeakerSegmentationModelConfig(
                    pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=config.DIAR_SEG_MODEL),
                    num_threads=config.CPU_THREADS),
                embedding=so.SpeakerEmbeddingExtractorConfig(
                    model=config.DIAR_EMB_MODEL, num_threads=config.CPU_THREADS),
                clustering=so.FastClusteringConfig(
                    num_clusters=key, threshold=config.DIAR_THRESHOLD),
                min_duration_on=0.3,
                min_duration_off=0.5,
            )
            if not cfg.validate():
                raise RuntimeError("說話者分離模型設定錯誤，請確認模型檔案存在")
            _diar[key] = so.OfflineSpeakerDiarization(cfg)
    return _diar[key]


# ---------- 各步驟 ----------
def _diarize_once(audio, num_speakers, progress, label):
    sd = get_diarizer(num_speakers)

    def cb(done, total):
        progress(label, done / max(total, 1))
        return 0

    result = sd.process(audio, callback=cb).sort_by_start_time()
    return [(r.start, r.end, r.speaker) for r in result]


def diarize(audio: np.ndarray, num_speakers: int | None, progress: ProgressFn):
    segs = _diarize_once(audio, num_speakers, progress, "說話者分離中")
    n = len({s for *_, s in segs})
    if num_speakers and n < num_speakers:
        # 指定人數時，分群偶爾會少分出講者；改用自動判斷再試一次，取較接近指定人數的結果
        alt = _diarize_once(audio, None, progress, "說話者分離（再確認）")
        if abs(len({s for *_, s in alt}) - num_speakers) < abs(n - num_speakers):
            segs = alt
    # 依首次出現順序重新編號：講者 1、講者 2…
    order = {}
    for _, _, s in segs:
        order.setdefault(s, len(order) + 1)
    return [(a, b, f"講者 {order[s]}") for a, b, s in segs]


def asr_device() -> str:
    m = get_asr()
    return str(getattr(m.model, "device", "cpu"))


def asr_selftest() -> str:
    """實際跑一小段辨識，確認 GPU 可用；GPU 失敗會自動改用 CPU。回傳實際使用的裝置。"""
    test = (np.random.default_rng(0).standard_normal(SR * 2) * 0.01).astype(np.float32)
    try:
        list(get_asr().transcribe(test, language="zh", beam_size=1, vad_filter=False)[0])
    except RuntimeError as e:
        _fallback_cpu(e)
    return asr_device()


def _fallback_cpu(e):
    global _asr
    print(f"\n[警告] GPU 語音辨識失敗（{e}），改用 CPU，速度會較慢")
    from faster_whisper import WhisperModel
    _asr = WhisperModel(config.ASR_MODEL, device="cpu", compute_type="int8",
                        cpu_threads=config.CPU_THREADS)


def transcribe(audio: np.ndarray, hotwords: str, progress: ProgressFn,
               start: float = 0.0, on_segment=None):
    """辨識 audio[start:]；on_segment(words_so_far, done_until) 用於定期存檔以便斷線接續。"""
    try:
        return _transcribe(get_asr(), audio, hotwords, progress, start, on_segment)
    except RuntimeError as e:
        if asr_device() == "cpu":
            raise
        _fallback_cpu(e)
        return _transcribe(get_asr(), audio, hotwords, progress, start, on_segment)


def _transcribe(model, audio, hotwords, progress, start=0.0, on_segment=None):
    prompt = BASE_PROMPT + (f"專有名詞：{hotwords}。" if hotwords else "")
    kw = dict(language="zh", task="transcribe", beam_size=config.ASR_BEAM,
              word_timestamps=True, vad_filter=True,
              vad_parameters={"threshold": 0.35, "min_silence_duration_ms": 1000,
                              "speech_pad_ms": 600},
              initial_prompt=prompt, hotwords=hotwords or None,
              condition_on_previous_text=False)  # 降低長音檔「重複幻覺」
    clip = audio[int(start * SR):]
    if str(getattr(model.model, "device", "cpu")) == "cuda" and config.ASR_BATCH > 1:
        from faster_whisper import BatchedInferencePipeline  # GPU 批次辨識，速度快數倍
        segments, info = BatchedInferencePipeline(model).transcribe(
            clip, batch_size=config.ASR_BATCH, **kw)
    else:
        segments, info = model.transcribe(clip, **kw)
    duration = len(audio) / SR
    words = []
    for seg in segments:
        progress("語音辨識中", min((seg.end + start) / duration, 1.0))
        if seg.words:
            words.extend((w.start + start, w.end + start, w.word) for w in seg.words)
        else:
            words.append((seg.start + start, seg.end + start, seg.text))
        if on_segment:
            on_segment(words, seg.end + start)
    return words, info.language


def _speaker_at(t0, t1, segs, last):
    """找出與 [t0,t1] 重疊最多的講者；無重疊則找最近的。"""
    best, best_ov = None, 0.0
    for a, b, s in segs:
        if a > t1:
            break
        ov = min(b, t1) - max(a, t0)
        if ov > best_ov:
            best, best_ov = s, ov
    if best:
        return best
    if not segs:
        return last or "講者 1"
    mid = (t0 + t1) / 2
    return min(segs, key=lambda x: min(abs(x[0] - mid), abs(x[1] - mid)))[2]


_END_PUNCT = "。！？!?…"


def align(words, segs, max_gap=1.5, max_len=220) -> list[Utterance]:
    """把字詞依時間對到講者，再合併為發言段落。"""
    utts: list[Utterance] = []
    last = None
    for t0, t1, w in words:
        spk = _speaker_at(t0, t1, segs, last)
        cur = utts[-1] if utts else None
        if (cur and cur.speaker == spk and t0 - cur.end < max_gap
                and not (len(cur.text) > max_len and cur.text[-1:] in _END_PUNCT)):
            cur.text += w
            cur.end = t1
        else:
            utts.append(Utterance(spk, t0, t1, w))
        last = spk
    for u in utts:
        u.text = _cc.convert(punctuate(u.text.strip()))
    return [u for u in utts if u.text]


def run(path: str, num_speakers: int | None = None, hotwords: str = "",
        progress: ProgressFn = lambda s, p: None, checkpoint: str | None = None,
        timings: dict | None = None) -> Transcript:
    """checkpoint：進度檔路徑。中斷後以相同參數再執行，會從上次進度繼續。"""
    import json
    import os
    import time
    timings = {} if timings is None else timings
    key = {"size": os.path.getsize(path), "num_speakers": num_speakers, "hotwords": hotwords}
    state = {}
    if checkpoint and os.path.exists(checkpoint):
        try:
            state = json.load(open(checkpoint, encoding="utf-8"))
            if state.get("key") != key:
                state = {}
        except Exception:
            state = {}
    last_save = [0.0]

    def save(force=False):
        if checkpoint and (force or time.time() - last_save[0] > 20):
            state["key"] = key
            tmp = checkpoint + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False)
            os.replace(tmp, checkpoint)
            last_save[0] = time.time()

    progress("讀取音訊", 0)
    audio = load_audio(path)
    if len(audio) < SR:
        raise ValueError("音訊長度過短或無法解析")

    if "segs" in state:
        segs = [tuple(x) for x in state["segs"]]
        print("  ↪ 沿用上次的講者分離結果")
    else:
        t = time.time()
        segs = diarize(audio, num_speakers, progress)
        timings["講者分離"] = time.time() - t
        state["segs"] = segs
        save(True)

    words = [tuple(w) for w in state.get("words", [])]
    done = state.get("asr_done", 0.0)
    if not state.get("asr_complete"):
        if done > 0:
            print(f"\n  ↪ 從上次中斷處（{fmt_ts(done)}）繼續語音辨識")

        def on_seg(new_words, until):
            state["words"] = words + new_words
            state["asr_done"] = until
            save()

        t = time.time()
        new, lang = transcribe(audio, hotwords, progress, start=done, on_segment=on_seg)
        timings["語音辨識"] = time.time() - t
        words += new
        state.update(words=words, asr_done=len(audio) / SR, asr_complete=True, lang=lang)
        save(True)
    progress("整合講者與逐字稿", 1.0)
    return Transcript(len(audio) / SR, state.get("lang", "zh"), align(words, segs))


def fmt_ts(t: float, srt=False) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if srt:
        return f"{int(h):02d}:{int(m):02d}:{int(s):02d},{int((s % 1) * 1000):03d}"
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}"
