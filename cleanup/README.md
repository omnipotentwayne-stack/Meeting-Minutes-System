# 逐字稿整理（整理版）

自動逐字稿產生後，由 Claude 的每日檢查任務依 `逐字稿整理規範.md` 整理成 `<資料夾名稱>_逐字稿_整理版.docx`，新增到同一個訪談資料夾（不覆蓋、不刪除任何檔案）。

手動使用：
```
cd cleanup && npm install
node build_clean_docx.js 整理稿.txt 輸出.docx 原始逐字稿.txt
```
整理稿格式見 `build_clean_docx.js` 開頭註解；給了原始逐字稿時會檢查時間碼都來自原稿。
