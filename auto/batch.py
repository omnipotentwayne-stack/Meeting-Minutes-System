"""在 Kaggle（免費 GPU）上執行：處理所有待處理的訪談資料夾。

每個資料夾：
1. 下載所有錄音 → 挑品質最好的一個
2. 用 app/ 的流程產生逐字稿與會議記錄（與 Colab 版完全相同）
3. 結果上傳回同一個資料夾，並寫入「_自動處理紀錄.txt」
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

from . import drive, scan, settings
from .select_audio import analyze, choose

# 減少 GPU 記憶體碎片（需在 torch 第一次使用 GPU 前設定）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

WORK = Path(os.getenv("MMS_WORK_DIR", "/tmp/mms_work"))   # 不放在 /kaggle/working，避免錄音被存成 Kaggle 輸出
MODELS = Path(os.getenv("MN_MODELS_DIR", "/tmp/mms_models"))
TW = timezone(timedelta(hours=8))


# ---------- 環境 ----------
def _preload_cuda_libs():
    """CTranslate2 需要 CUDA 12 的 cuBLAS 與 cuDNN 9；從 pip 套件的位置預先載入。"""
    import ctypes
    import glob
    import site
    dirs = []
    for sp in site.getsitepackages() + [site.getusersitepackages()]:
        dirs += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
    for pat in ("libcublasLt.so.12*", "libcublas.so.12*", "libcudnn.so.9*", "libcudnn_*.so.9*"):
        for d in dirs:
            for f in sorted(glob.glob(os.path.join(d, pat))):
                try:
                    ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def setup_models():
    """安裝套件、下載模型（與 Colab 版步驟 1 相同的模型）。回傳是否有 GPU。"""
    import torch
    gpu = torch.cuda.is_available()
    print(f"{'✅ GPU：' + torch.cuda.get_device_name(0) if gpu else '⚠️ 沒有 GPU，改用 CPU（會很慢）'}")
    pkgs = ["faster-whisper", "ctranslate2>=4.5", "sherpa-onnx", "opencc-python-reimplemented", "python-docx"]
    if gpu:
        pkgs += ["nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"]
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)
    if gpu:
        _preload_cuda_libs()

    cap = torch.cuda.get_device_capability(0) if gpu else (0, 0)
    os.environ.update(
        MN_MODELS_DIR=str(MODELS), MN_DATA_DIR="/tmp/mms_data", MN_THREADS=str(os.cpu_count() or 2),
        MN_ASR_DEVICE="cuda" if gpu else "cpu",
        MN_ASR_COMPUTE=("float16" if cap >= (7, 0) else "float32") if gpu else "int8",
        MN_LLM_BACKEND="transformers",
        MN_LLM_HF_ID="Qwen/Qwen3-4B-Instruct-2507" if gpu else "Qwen/Qwen3-1.7B",
    )
    # 分段摘要每段字數調小，降低 GPU 記憶體用量（第 10 號曾在產生會議記錄時 CUDA out of memory）
    os.environ.setdefault("MN_LLM_CHUNK_CHARS", "3000")
    from huggingface_hub import hf_hub_download, snapshot_download
    print("⬇️ 下載模型…")
    snapshot_download("SoybeanMilk/faster-whisper-Breeze-ASR-25", local_dir=MODELS / "breeze-asr-25-ct2",
                      allow_patterns=["*.json", "model.bin"])

    def get(repo, fn, dest):
        dest = MODELS / dest
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(hf_hub_download(repo, fn), dest)
    get("csukuangfj/sherpa-onnx-pyannote-segmentation-3-0", "model.onnx", "diar/segmentation.onnx")
    get("csukuangfj/speaker-embedding-models",
        "3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx", "diar/embedding.onnx")
    get("csukuangfj/sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12",
        "model.onnx", "punct/model.onnx")

    from app import pipeline
    dev = pipeline.asr_selftest()
    print(f"🔍 語音辨識使用：{'GPU ⚡' if dev == 'cuda' else 'CPU'}")
    return gpu


# ---------- 單一資料夾 ----------
def _now() -> str:
    return datetime.now(TW).strftime("%Y-%m-%d %H:%M")


def _finish(job: scan.Job, work: Path, out: Path, log: list[str], ok: bool, t0: float):
    """上傳 out/ 內的結果與紀錄檔（雲端已有同名檔時改用新名字，絕不覆蓋）。"""
    uploaded = []
    if out.exists():
        for p in sorted(out.iterdir()):
            if (p.is_file() and not scan.is_audio(p.name)
                    and not p.name.endswith(("_處理進度.json", "_摘要進度.json", ".tmp"))):
                try:
                    uploaded.append(drive.upload(p, job.folder))
                except Exception as e:
                    log.append(f"⚠️ 上傳失敗：{p.name}（{e}）")
    log += ["", "已存入此資料夾：", *[f"  {n}" for n in uploaded],
            "", f"耗時 {int(time.time() - t0) // 60} 分鐘（{_now()} 結束）",
            "", "⚠️ AI 產生的逐字稿與會議記錄僅供參考，引用前請對照錄音覆核。",
            "講者標示為「講者 1」「講者 2」；要改成真實姓名，可在 Colab 版筆記本用步驟 4。"]
    lp = work / (settings.LOG_NAME if ok else f"{settings.FAIL_PREFIX}{job.failures + 1}.txt")
    lp.write_text("\n".join(log), "utf-8")
    drive.upload(lp, job.folder)


def process_minutes(job: scan.Job) -> bool:
    """逐字稿已完成、只補產生會議記錄：讀「_處理資料.json」，不重新辨識，只新增會議記錄檔。"""
    from app import colab, export, pipeline, summarize
    from app.pipeline import Transcript

    try:
        pipeline.unload_asr()  # 開機自我測試載入的語音辨識模型先讓出 GPU 記憶體
    except Exception:
        pass

    work = WORK / f"{job.number:03d}"
    shutil.rmtree(work, ignore_errors=True)
    out = work / "out"
    out.mkdir(parents=True)
    log = [f"自動處理紀錄（{_now()} 開始）", "",
           "逐字稿先前已完成，這次只補產生會議記錄（不重新辨識、不更動既有檔案）。", ""]
    ok = False
    t0 = time.time()
    try:
        item = max(job.data, key=lambda f: f.get("ModTime", ""))  # 最新的處理資料
        local = drive.download(job.folder, item["Path"], work / "data" / item["Name"])
        d = json.loads(local.read_text("utf-8"))
        tr = Transcript.from_dict(d["transcript"])
        meta = d.get("meta") or {"title": job.title}
        meta.setdefault("title", job.title)
        log += [f"使用處理資料：{item['Path']}", ""]
        minutes = summarize.make_minutes(tr, meta, colab.Progress())
        title = colab.safe_name(meta["title"])
        (out / f"{title}_會議記錄.md").write_text(minutes, "utf-8")
        export.md_to_docx(minutes, str(out / f"{title}_會議記錄.docx"))
        log += ["✅ 會議記錄已產生"]
        ok = True
    except Exception as e:
        log += ["❌ 補產生會議記錄失敗：", "".join(traceback.format_exception_only(type(e), e)).strip(), "",
                f"下次排程會再試（最多 {settings.MAX_RETRIES} 次）；逐字稿不受影響。"]
        traceback.print_exc()
    _finish(job, work, out, log, ok, t0)
    shutil.rmtree(work, ignore_errors=True)
    try:
        summarize.unload_llm()
    except Exception:
        pass
    return ok


def process_job(job: scan.Job) -> bool:
    if job.minutes_only:
        return process_minutes(job)
    from app import colab, pipeline

    work = WORK / f"{job.number:03d}"
    shutil.rmtree(work, ignore_errors=True)
    src, out = work / "src", work / "out"
    out.mkdir(parents=True)
    log = [f"自動處理紀錄（{_now()} 開始）", ""]
    ok = False
    t0 = time.time()
    try:
        # 1. 下載所有錄音並挑出最佳的一個（同名檔放在不同子資料夾也不會互相覆蓋）
        qs = []
        for i, f in enumerate(job.audio):
            p = drive.download(job.folder, f["Path"], src / str(i) / f["Name"])
            q = analyze(p)
            q.path = Path(f["Path"])  # 紀錄中顯示雲端硬碟上的相對路徑
            q.local = p  # type: ignore[attr-defined]
            qs.append(q)
        best, report = choose(qs)
        log += [report, ""]
        print(report)
        audio = out / best.local.name  # type: ignore[attr-defined]
        shutil.move(str(best.local), audio)  # type: ignore[attr-defined]
        shutil.rmtree(src, ignore_errors=True)

        # 2. 逐字稿與會議記錄（與 Colab 版相同流程）
        meta = dict(title=job.title, date="", location="", chair="",
                    num_speakers=int(settings.NUM_SPEAKERS) if settings.NUM_SPEAKERS else None,
                    hotwords=job.hotwords)
        tr, minutes, _ = colab.process(str(audio), meta, make_summary=True, restart=True)
        n_spk = len({u.speaker for u in tr.utterances})
        log += [f"✅ 完成：{len(tr.utterances)} 段發言、{n_spk} 位講者、音檔長 {pipeline.fmt_ts(tr.duration)}",
                f"會議記錄：{'已產生' if minutes else '未產生'}"]
        ok = True
    except Exception as e:
        has_tr = out.exists() and any("逐字稿" in p.name for p in out.iterdir())
        log += ["❌ 處理失敗：", "".join(traceback.format_exception_only(type(e), e)).strip(), "",
                f"逐字稿已完成，只有會議記錄未產生；下次排程會只補產生會議記錄（最多 {settings.MAX_RETRIES} 次），不會重新辨識。"
                if has_tr else
                f"下次排程會自動重試（最多 {settings.MAX_RETRIES} 次）；之前的紀錄都會保留。"]
        traceback.print_exc()

    # 3. 上傳結果（失敗時也上傳已完成的部分，例如逐字稿已產生但摘要失敗）
    _finish(job, work, out, log, ok, t0)
    shutil.rmtree(work, ignore_errors=True)
    return ok


def main():
    print(f"🎙️ 自動逐字稿（{_now()}）")
    jobs = scan.find_pending()
    if not jobs:
        print("沒有待處理的資料夾，結束。")
        return
    jobs = jobs[: settings.MAX_PER_RUN]
    print(f"本次處理 {len(jobs)} 個：{', '.join(f'第 {j.number:02d} 號' for j in jobs)}")
    setup_models()
    results = []
    for j in jobs:
        print(f"\n===== 第 {j.number:02d} 號 =====")
        results.append(process_job(j))
        try:
            from app import pipeline
            pipeline.unload_asr()
        except Exception:
            pass
    print(f"\n🎉 全部結束：成功 {sum(results)} 個，失敗 {len(results) - sum(results)} 個")
