# IEMOCAP 四類情緒辨識 v2
本次實驗結果在 main_results/summary.csv。Fusion 是含 Qwen 的三模型融合，WithoutLLM 是雙模型。baseline 為原版實驗存檔。predictions.csv 含每句的真實類別與預測，*_matrix.csv 的列是真值、欄為預測。ang 生氣、hap 快樂（含興奮）、sad 悲傷、neu 中性。

## Windows 使用
請先解壓縮。若先前已完成舊版解壓，可將 IEMOCAP_v2 放在 Downloads，與 IEMOCAP_Project 並列。程式會尋找本層、上層或旁邊 IEMOCAP_Project 內的 IEMOCAP_full_release。需要 Session1 至 Session5 的 sentences/wav、dialog/EmoEvaluation 及 dialog/transcriptions。沒有收錄原始資料或模型。

在本資料夾的檔案總管網址列輸入 powershell，使用 Python 3.12 執行以下指令。
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify.py
```
verify.py 只需已附的分數檔，按簡報中的固定權重驗算五種方法，不需要音檔和模型。若要從原始資料重跑，先備份 main_results，再執行
```powershell
.\.venv\Scripts\python.exe rerun.py
```
首次會從 Hugging Face 下載 Qwen2.5-0.5B-Instruct 的 ONNX Q4 版與 tokenizer。請預留 4 GB 額外空間。整體重跑會更新 main_results。平台和套件差異可能使結果略有不同。驗算程式使用原報告權重，重跑若選出不同權重請依 validation.csv 調整。

## 實驗設計
acoustic.py 與 sound.py 提取 137 維 MFCC 等統計特徵及 88 維 eGeMAPSv02。embed.py 凍結 Qwen 權重，讀取最後隱藏層，將句內 token 平均與終止 token 向量串接。primary.py 用邏輯斯迴歸學習標註，另以 TF-IDF 搭配邏輯斯迴歸建立基準。原版 Qwen 是零樣本選項作答，因此兩版的監督條件不同。
第 1–3 組訓練、第 4 組驗證。validation.csv 中每單位代表 10%，聲音至少 10%，三項合計 10。分別選出含和不含 Qwen 的最高驗證 Macro-F1，再以第 1–4 組重新訓練，第 5 組測試。檔名結尾 4 和 5 分別代表驗證和測試的四類分數。只檢驗一組測試講者，未證明統計顯著性。額外檢查以 corpus.py 載入的逐字稿全文完全相同為準。
資料來源為 Busso 等人（2008）IEMOCAP。模型來源 https://huggingface.co/onnx-community/Qwen2.5-0.5B-Instruct 。聲學特徵使用 openSMILE 2.6.0，請依各自授權使用。
