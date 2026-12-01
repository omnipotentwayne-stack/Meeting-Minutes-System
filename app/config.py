"""全域設定：可用環境變數覆寫。"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.getenv("MN_MODELS_DIR", BASE_DIR / "models"))
DATA_DIR = Path(os.getenv("MN_DATA_DIR", BASE_DIR / "data"))

# 語音辨識：MediaTek Breeze-ASR-25（Whisper large-v2 針對台灣華語/中英混用微調）
ASR_MODEL = os.getenv("MN_ASR_MODEL", str(MODELS_DIR / "breeze-asr-25-ct2"))
ASR_DEVICE = os.getenv("MN_ASR_DEVICE", "auto")          # auto / cpu / cuda
ASR_COMPUTE = os.getenv("MN_ASR_COMPUTE", "int8")         # int8 / float16 / int8_float16
ASR_BEAM = int(os.getenv("MN_ASR_BEAM", "5"))
ASR_BATCH = int(os.getenv("MN_ASR_BATCH", "8"))  # GPU 批次大小（僅 GPU 時使用）
CPU_THREADS = int(os.getenv("MN_THREADS", str(os.cpu_count() or 4)))

# 說話者分離：pyannote segmentation-3.0 + 3D-Speaker ERes2NetV2（中文）
DIAR_SEG_MODEL = os.getenv("MN_DIAR_SEG", str(MODELS_DIR / "diar" / "segmentation.onnx"))
DIAR_EMB_MODEL = os.getenv("MN_DIAR_EMB", str(MODELS_DIR / "diar" / "embedding.onnx"))
DIAR_THRESHOLD = float(os.getenv("MN_DIAR_THRESHOLD", "0.8"))  # 越大 → 講者越少

# 標點還原：CT-Transformer（中英）
PUNCT_MODEL = os.getenv("MN_PUNCT", str(MODELS_DIR / "punct" / "model.onnx"))

# 摘要 LLM（GGUF，llama.cpp 本地推論）
LLM_MODEL = os.getenv("MN_LLM_MODEL", str(MODELS_DIR / "llm" / "qwen3-4b-instruct-2507-q4_k_m.gguf"))
LLM_CTX = int(os.getenv("MN_LLM_CTX", "16384"))
LLM_CHUNK_CHARS = int(os.getenv("MN_LLM_CHUNK_CHARS", "5000"))  # 長會議分段摘要的每段字數
LLM_GPU_LAYERS = int(os.getenv("MN_LLM_GPU_LAYERS", "0"))
# 後端：llamacpp（GGUF，本機 CPU）或 transformers（Hugging Face 模型，適合 Colab GPU）
LLM_BACKEND = os.getenv("MN_LLM_BACKEND", "llamacpp")
LLM_HF_ID = os.getenv("MN_LLM_HF_ID", "Qwen/Qwen3-4B-Instruct-2507")

DATA_DIR.mkdir(parents=True, exist_ok=True)
