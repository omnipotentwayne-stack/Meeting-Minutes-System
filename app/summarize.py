"""以本地 LLM（llama.cpp）將逐字稿整理為專業會議記錄。長會議採分段摘要 → 彙整。"""
from __future__ import annotations

import re
import threading
from collections import defaultdict

import opencc

from . import config
from .pipeline import Transcript, fmt_ts

_cc = opencc.OpenCC("s2twp")
_lock = threading.Lock()
_llm = None

SYSTEM = (
    "你是一位專業的會議記錄秘書，服務於台灣企業。"
    "請一律使用台灣正體中文與台灣慣用語（例如：軟體、資訊、品質、專案、網路），"
    "語氣正式、精確、條理分明。只根據逐字稿內容整理，不可捏造未出現的資訊；"
    "逐字稿可能有語音辨識錯字，請依上下文合理修正。人名一律沿用逐字稿中的講者名稱。"
)

CHUNK_PROMPT = """以下是會議逐字稿的第 {i}/{n} 段（格式：[時間] 講者：內容）。
本段出現的講者：{speakers}
請忠實擷取本段內容，以條列輸出下列五項（後四項沒有就寫「無」，絕不可虛構）：
0. 本段內容概述（必填：依時間順序，逐一說明每位講者講了什麼，保留具體數字、日期、名詞）
1. 討論議題與重點（註明是哪位講者提出的觀點）
2. 決議或共識
3. 待辦事項（事項／負責人／期限，未提及寫「未指定」）
4. 尚待釐清的問題

逐字稿：
{text}"""

FINAL_PROMPT = """請根據以下{src}，撰寫一份專業的正式會議記錄，使用 Markdown，嚴格依照下列章節與格式輸出（不要輸出其他章節、不要加前言或結語）：

## 二、會議摘要
（以 3～6 句完整段落說明會議目的、主要討論內容與結論）

## 三、討論事項
（依議題分項，每項使用「### 議題 N：標題」，下方條列重點，並標示提出意見的講者）

## 四、決議事項
（編號條列；若無明確決議，寫「本次會議無明確決議」）

## 五、待辦事項
| 編號 | 待辦事項 | 負責人 | 期限 |
|---|---|---|---|
（未提及負責人或期限填「未指定」）

## 六、與會者發言重點
（每位講者一段：「**講者名稱**：重點摘要」）

## 七、待釐清事項與後續追蹤
（條列）

【重要規則】
- 與會者僅有：{speakers}。不得出現其他人名，負責人只能填這些講者或「未指定」。
- 所有內容必須能在下方資料中找到依據；資料中沒有的議題、決議、數字、期限一律不可自行補充。
- 若會議內容簡短或缺乏正式議題，就如實簡短記錄，不要為了填滿章節而編造。

{label}：
{text}"""


def get_llm():
    global _llm
    with _lock:
        if _llm is None:
            if config.LLM_BACKEND == "transformers":
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(config.LLM_HF_ID)
                cuda = torch.cuda.is_available()
                # 有多張 GPU（例如 Kaggle T4 x2）時把模型分散到各張卡，避免單卡記憶體不足（OOM）
                dmap = ("auto" if torch.cuda.device_count() > 1 else "cuda") if cuda else None
                model = AutoModelForCausalLM.from_pretrained(
                    config.LLM_HF_ID, torch_dtype=torch.float16 if cuda else torch.float32,
                    device_map=dmap)
                model.eval()
                _llm = (tok, model)
            else:
                from llama_cpp import Llama
                _llm = Llama(model_path=config.LLM_MODEL, n_ctx=config.LLM_CTX,
                             n_threads=config.CPU_THREADS, n_gpu_layers=config.LLM_GPU_LAYERS,
                             verbose=False)
    return _llm


def unload_llm():
    """釋放 LLM 記憶體（Colab 等資源有限的環境使用）。"""
    global _llm
    _llm = None
    try:
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    except Exception:
        pass


PREFILL_BLOCK = 1024  # 分段預先填入時每段的 token 數


def _prefill(model, ids, block: int):
    """把提示（最後一個 token 除外）分段送入模型，建立 KV 快取，回傳快取。
    提示不長時回傳 None（直接交給 generate 處理）。"""
    n = ids.shape[1] - 1  # 最後一個 token 留給 generate 產生第一個輸出
    if n <= block:
        return None
    from transformers import DynamicCache
    cache = DynamicCache()
    base = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    for s in range(0, n, block):
        # 只跑主體（不算整段的詞表 logits），注意力只在本段 × 已快取長度上計算
        base(input_ids=ids[:, s:min(s + block, n)], past_key_values=cache, use_cache=True)
    return cache


def _generate(messages, max_tokens) -> str:
    llm = get_llm()
    if config.LLM_BACKEND == "transformers":
        import torch
        tok, model = llm
        enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt", enable_thinking=False)
        ids = enc["input_ids"].to(model.device)
        mask = enc["attention_mask"].to(model.device)
        for attempt in range(2):
            try:
                with torch.inference_mode():
                    # 長提示分段預先填入快取（chunked prefill）：一次處理整段長提示時，
                    # T4 上的注意力矩陣可能一次要 10～15 GiB（06、09 號曾因此 CUDA OOM）
                    cache = _prefill(model, ids, PREFILL_BLOCK if attempt == 0 else PREFILL_BLOCK // 4)
                    kw = {"past_key_values": cache} if cache is not None else {}
                    out = model.generate(ids, attention_mask=mask,
                                         max_new_tokens=max_tokens, do_sample=True,
                                         temperature=0.2, top_p=0.9, repetition_penalty=1.05,
                                         pad_token_id=tok.eos_token_id, **kw)
                break
            except torch.OutOfMemoryError:
                # GPU 記憶體不足：釋放暫存後以更小的分段再試一次（只重試一次）
                import gc
                cache = None
                gc.collect()
                torch.cuda.empty_cache()
                if attempt:
                    raise
        return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    out = llm.create_chat_completion(messages=messages, temperature=0.2, top_p=0.9,
                                     repeat_penalty=1.1, max_tokens=max_tokens)
    return out["choices"][0]["message"]["content"]


def _chat(prompt: str, max_tokens=2048) -> str:
    text = _generate([{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": prompt}], max_tokens)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return _cc.convert(text)


def transcript_lines(tr: Transcript) -> list[str]:
    return [f"[{fmt_ts(u.start)}] {u.speaker}：{u.text}" for u in tr.utterances]


def _chunks(lines: list[str], size: int) -> list[str]:
    chunks, cur, n = [], [], 0
    for ln in lines:
        if n + len(ln) > size and cur:
            chunks.append("\n".join(cur))
            cur, n = [], 0
        cur.append(ln)
        n += len(ln) + 1
    if cur:
        chunks.append("\n".join(cur))
    return chunks


def speaker_stats(tr: Transcript):
    t, c = defaultdict(float), defaultdict(int)
    for u in tr.utterances:
        t[u.speaker] += u.end - u.start
        c[u.speaker] += len(u.text)
    total = sum(t.values()) or 1
    return sorted(((s, t[s], t[s] / total, c[s]) for s in t), key=lambda x: -x[1])


def _speakers_in(text: str) -> list[str]:
    seen = []
    for m in re.finditer(r"\] (.+?)：", text):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen


def _unknown_names(body: str, speakers: list[str]) -> set[str]:
    """檢查「與會者發言重點」章節中是否出現不存在的講者（LLM 幻覺偵測）。"""
    i = body.find("## 六")
    sec = body[i:body.find("## 七")] if i >= 0 else ""
    names = {n.strip(" ：:") for n in re.findall(r"\*\*([^*\n]{1,20}?)\s*[：:]?\s*\*\*", sec)}
    return {n for n in names if n and not any(n == s or s in n for s in speakers)}


def make_minutes(tr: Transcript, meta: dict, progress=lambda s, p: None,
                 cache: str | None = None) -> str:
    """cache：分段筆記暫存檔。中斷後重跑，已完成的段落不會重做。"""
    lines = transcript_lines(tr)
    full = "\n".join(lines)
    speakers = _speakers_in(full)
    spk = "、".join(speakers)
    if len(full) <= config.LLM_CHUNK_CHARS * 1.5:
        src, label, text = "會議逐字稿", "逐字稿", full
    else:
        parts = _chunks(lines, config.LLM_CHUNK_CHARS)
        import hashlib
        import json
        import os
        done = {}
        if cache and os.path.exists(cache):
            try:
                done = json.load(open(cache, encoding="utf-8"))
            except Exception:
                done = {}
        notes = []
        for i, p in enumerate(parts, 1):
            h = hashlib.md5(f"{i}/{len(parts)}\n{p}".encode()).hexdigest()
            if h not in done:
                progress(f"分段摘要 {i}/{len(parts)}", (i - 1) / (len(parts) + 1))
                done[h] = _chat(CHUNK_PROMPT.format(
                    i=i, n=len(parts), text=p, speakers="、".join(_speakers_in(p))), 1500)
                if cache:
                    with open(cache, "w", encoding="utf-8") as f:
                        json.dump(done, f, ensure_ascii=False)
            notes.append(f"【第 {i} 段】\n" + done[h])
        src, label, text = "各段會議重點筆記（依時間順序）", "分段筆記", "\n\n".join(notes)
    progress("彙整會議記錄", 0.9)
    prompt = FINAL_PROMPT.format(src=src, label=label, text=text, speakers=spk)
    body = _clean_body(_chat(prompt, 3000))
    bad = _unknown_names(body, speakers)
    if bad:  # 出現虛構人名 → 以更嚴格的指示重試一次
        progress("校正會議記錄", 0.95)
        body = _clean_body(_chat(prompt + f"\n\n（注意：上一次輸出錯誤地出現了不存在的人名「{'、'.join(bad)}」，"
                                 f"與會者只有 {spk}，請嚴格依據資料重寫。）", 3000))
    return header(tr, meta) + "\n\n" + body + "\n"


def _clean_body(body: str) -> str:
    body = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", body.strip())
    i = body.find("## 二")
    return body[i:] if i >= 0 else body


def header(tr: Transcript, meta: dict) -> str:
    stats = speaker_stats(tr)
    title = meta.get("title") or "會議"
    rows = "\n".join(f"| {s} | {fmt_ts(sec)} | {pct:.0%} |" for s, sec, pct, _ in stats)
    return f"""# {title} 會議記錄

## 一、會議資訊
- **會議名稱**：{title}
- **會議日期**：{meta.get('date') or '未填寫'}
- **會議地點**：{meta.get('location') or '未填寫'}
- **主席**：{meta.get('chair') or '未填寫'}
- **記錄**：AI 自動會議記錄系統（請人工覆核）
- **會議時長**：{fmt_ts(tr.duration)}
- **與會者（{len(stats)} 位）**：{'、'.join(s for s, *_ in stats)}

| 講者 | 發言時間 | 發言比例 |
|---|---|---|
{rows}"""
