"""自動處理的設定。全部可用環境變數覆寫（GitHub Actions 的 vars 或 Kaggle 執行時的設定）。"""
import os

# rclone 遠端名稱（rclone.conf 中的 [gdrive]）；root_folder_id 已指向「錄音/逐字稿」資料夾
REMOTE = os.getenv("MMS_REMOTE", "gdrive:")
RCLONE_CONFIG = os.getenv("RCLONE_CONFIG", "")

# 只處理編號 >= START_NUMBER 的資料夾（01～09 已手動處理）
START_NUMBER = int(os.getenv("MMS_START_NUMBER", "10"))

# 錄音最後一個檔案上傳後至少等多久才處理（分鐘），避免還在上傳就開始
SETTLE_MINUTES = int(os.getenv("MMS_SETTLE_MINUTES", "30"))

# 每次執行最多處理幾個資料夾（Kaggle 單次 GPU 執行上限 12 小時）
MAX_PER_RUN = int(os.getenv("MMS_MAX_PER_RUN", "6"))

# 講者人數：空白＝自動判斷（與先前手動處理的設定相同）
NUM_SPEAKERS = os.getenv("MMS_NUM_SPEAKERS", "").strip()

# 所有訪談共用的專有名詞（逗號分隔）；資料夾名稱中的姓名與單位會自動加入
HOTWORDS = os.getenv("MMS_HOTWORDS", "").strip()

# 處理成功後寫入的紀錄檔；存在即代表這個資料夾已處理完成
LOG_NAME = "_自動處理紀錄.txt"
# 處理失敗時寫入「_自動處理失敗_1.txt」「_自動處理失敗_2.txt」…（不覆蓋、不刪除舊紀錄）
FAIL_PREFIX = "_自動處理失敗_"
# 同一個資料夾最多自動重試幾次；超過就不再嘗試，等人工處理
MAX_RETRIES = int(os.getenv("MMS_MAX_RETRIES", "3"))

# 檔名包含這些字的錄音視為不完整，優先排除
EXCLUDE_WORDS = ("不完整", "不全", "中斷", "斷掉", "incomplete", "partial")

AUDIO_EXT = (".mp3", ".m4a", ".wav", ".mp4", ".aac", ".flac", ".ogg", ".opus", ".webm",
             ".wma", ".mov", ".amr", ".3gp", ".m4v", ".mkv")
