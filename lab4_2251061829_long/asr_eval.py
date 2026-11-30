"""Đánh giá độ rõ (intelligibility) TỰ ĐỘNG bằng ASR Whisper – thay cho phần nghe chủ quan khi chưa có người nghe.

Mỗi file nghe mù trong audio_output/blind/ được Whisper (faster-whisper, model "small", tiếng Việt, chạy offline trên CPU)
chép lại thành văn bản, chuẩn hoá về 16 từ của miền hẹp, rồi so với câu chuẩn bằng WER.
Kết quả: results/G_asr_intelligibility.csv (theo file) và in bảng trung bình theo phương pháp.

Lưu ý khi diễn giải: đây là thước đo khách quan "máy nghe được bao nhiêu từ", KHÔNG thay thế được MOS do người nghe chấm
(naturalness/continuity). ASR cũng có sai số riêng, nhất là với câu ngắn, tên riêng và giọng tổng hợp lạ.

    python asr_eval.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from faster_whisper import WhisperModel

from rate_blind import to_vocab

BLIND = Path("audio_output/blind")
KEY = Path("results/blind_key.csv")
OUT = Path("results/G_asr_intelligibility.csv")


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    d[:, 0], d[0, :] = np.arange(len(r) + 1), np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    return d[-1, -1] / max(len(r), 1)


def main():
    key = pd.read_csv(KEY)
    model = WhisperModel("small", device="cpu", compute_type="int8")
    rows = []
    for _, k in key.iterrows():
        y, fs = sf.read(BLIND / f"{k.code}.wav", dtype="float32")
        segs, _ = model.transcribe(y, language="vi", beam_size=5, temperature=0.0,
                                   condition_on_previous_text=False, vad_filter=False)
        raw = " ".join(s.text.strip() for s in segs)
        hyp = to_vocab(raw)
        w = wer(k["văn_bản_chuẩn"], hyp)
        rows.append(dict(code=k.code, phương_pháp=k["phương_pháp"], câu=k["câu"], chuẩn=k["văn_bản_chuẩn"],
                         asr_raw=raw, asr_norm=hyp, WER=round(w, 3), intelligibility_pct=round(100 * max(0.0, 1 - w), 1)))
        print(f"{k.code} [{k['phương_pháp']:<15}] WER={w:.2f} | {raw}")
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print("\nIntelligibility tự động (ASR) trung bình theo phương pháp (%):")
    print(df.groupby("phương_pháp")["intelligibility_pct"].mean().round(1).to_string())


if __name__ == "__main__":
    main()
