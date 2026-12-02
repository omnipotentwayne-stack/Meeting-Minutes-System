"""由 GitHub Actions 呼叫：把處理工作送到 Kaggle 的免費 GPU 執行。

- 雲端硬碟的授權（rclone.conf）放在一個「私人」Kaggle 資料集，只有你看得到
- 程式碼（app/ 與 auto/）打包進 Kaggle 程式，每次送出都是最新版本
- Kaggle 上一次的工作還在跑，就不重複送出

需要的環境變數：KAGGLE_USERNAME、KAGGLE_API_TOKEN（或 KAGGLE_KEY）、RCLONE_CONFIG（rclone.conf 路徑）
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KERNEL_SLUG = os.getenv("MMS_KERNEL_SLUG", "mms-auto-transcribe")
DATASET_SLUG = os.getenv("MMS_DATASET_SLUG", "mms-drive-auth")
# 這些設定會一起送到 Kaggle（不含任何金鑰）
PASS_ENV = ("MMS_START_NUMBER", "MMS_SETTLE_MINUTES", "MMS_MAX_PER_RUN", "MMS_MAX_RETRIES", "MMS_NUM_SPEAKERS", "MMS_HOTWORDS")


def kaggle(*args: str, check=True) -> subprocess.CompletedProcess:
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:2])} 失敗：{(r.stderr or r.stdout).strip()[-500:]}")
    return r


def kernel_busy(user: str) -> bool:
    r = kaggle("kernels", "status", f"{user}/{KERNEL_SLUG}", check=False)
    text = (r.stdout + r.stderr).lower()
    return r.returncode == 0 and any(s in text for s in ("running", "queued"))


def ensure_dataset(user: str, conf: Path, update: bool):
    """建立（或更新）私人資料集，內含 rclone.conf。"""
    exists = kaggle("datasets", "status", f"{user}/{DATASET_SLUG}", check=False).returncode == 0
    if exists and not update:
        return
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "rclone.conf").write_bytes(conf.read_bytes())
        (d / "dataset-metadata.json").write_text(json.dumps({
            "title": DATASET_SLUG, "id": f"{user}/{DATASET_SLUG}",
            "licenses": [{"name": "CC0-1.0"}]}))
        if exists:
            kaggle("datasets", "version", "-p", str(d), "-m", "更新雲端硬碟授權")
        else:
            kaggle("datasets", "create", "-p", str(d))  # 不加 --public → 預設為私人
    print("🔐 已上傳雲端硬碟授權到私人 Kaggle 資料集，等待處理完成…")
    for _ in range(40):
        time.sleep(15)
        r = kaggle("datasets", "status", f"{user}/{DATASET_SLUG}", check=False)
        if "ready" in r.stdout.lower():
            return
    print("⚠️ 資料集尚未就緒，仍繼續送出（Kaggle 會在開始執行時等待）")


def bundle_code() -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for pkg in ("app", "auto"):
            for p in sorted((ROOT / pkg).rglob("*.py")):
                t.add(p, arcname=str(p.relative_to(ROOT)))
    return base64.b64encode(buf.getvalue()).decode()


BOOT = '''# 由 GitHub Actions 自動產生，請勿手動修改（下次排程會覆蓋）
import base64, glob, io, os, subprocess, sys, tarfile
os.environ.update({env})
CODE = "{code}"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(CODE)), mode="r:gz").extractall("/tmp/mms_code")
sys.path.insert(0, "/tmp/mms_code")

confs = glob.glob("/kaggle/input/**/rclone.conf", recursive=True)
if not confs:
    raise SystemExit("找不到 rclone.conf：請確認私人資料集 {dataset} 已加到這個 Kaggle 程式")
os.makedirs("/tmp/rclone", exist_ok=True)
subprocess.run(["cp", confs[0], "/tmp/rclone/rclone.conf"], check=True)
os.environ["RCLONE_CONFIG"] = "/tmp/rclone/rclone.conf"
if subprocess.run(["which", "rclone"], capture_output=True).returncode != 0:
    subprocess.run("curl -fsSL https://rclone.org/install.sh | bash > /dev/null", shell=True, check=True)

from auto import batch
batch.main()
'''


def build_kernel(user: str, out: Path):
    env = {k: os.environ[k] for k in PASS_ENV if os.getenv(k)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.py").write_text(BOOT.format(env=repr(env), code=bundle_code(), dataset=DATASET_SLUG), "utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{KERNEL_SLUG}",
        "title": KERNEL_SLUG,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{DATASET_SLUG}"],
        "competition_sources": [],
        "kernel_sources": [],
    }, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-auth", action="store_true", help="重新上傳 rclone.conf（換過授權時使用）")
    ap.add_argument("--dry-run", action="store_true", help="只產生 Kaggle 程式，不送出")
    a = ap.parse_args()
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if not user:
        sys.exit("缺少 KAGGLE_USERNAME")
    out = Path(tempfile.mkdtemp()) / "kernel"
    build_kernel(user, out)
    if a.dry_run:
        print(f"已產生：{out}")
        return
    if kernel_busy(user):
        print("⏳ Kaggle 上一次的工作還在執行，這次先不送出。")
        return
    ensure_dataset(user, Path(os.environ["RCLONE_CONFIG"]), a.update_auth)
    if os.getenv("MMS_PENDING") == "0":
        print("目前沒有待處理的資料夾，只更新授權，不啟動 GPU。")
        return
    r = kaggle("kernels", "push", "-p", str(out))
    print("🚀 已送到 Kaggle GPU 執行。")
    print("   進度可到 Kaggle 網站 → Your Work → Code →", KERNEL_SLUG, "查看（只有你看得到）")
    if r.stdout.strip():
        print("  ", r.stdout.strip().splitlines()[-1])


if __name__ == "__main__":
    main()
