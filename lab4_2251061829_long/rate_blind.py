"""Nghe mù 9 file trong audio_output/blind/ và ghi điểm vào ratings.csv (Lab 4, mục G).

Cách dùng (mỗi người nghe chạy một lần, đặt tên khác nhau):
    python rate_blind.py --listener long
    python rate_blind.py --listener ban_A

Với mỗi file: nghe (có thể nghe lại), gõ lại câu nghe được (có dấu hoặc không dấu, số viết bằng chữ số cũng được),
rồi cho điểm độ tự nhiên và độ liền mạch từ 1 (rất kém) đến 5 (rất tốt).
Người nghe KHÔNG được xem results/blind_key.csv (khóa cho biết file nào là phương pháp nào).
Sau khi nghe xong, chạy lại notebook (hoặc ô G) để cập nhật bảng so sánh.
"""
import argparse
import csv
import random
import unicodedata
from pathlib import Path

import sounddevice as sd
import soundfile as sf

VOCAB = ["mời", "khách", "hàng", "số", "không", "một", "hai", "ba", "bốn",
         "năm", "sáu", "bảy", "tám", "chín", "đến", "quầy"]
DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def strip_accents(s):
    s = s.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").lower()


PLAIN = {strip_accents(w): w for w in VOCAB}   # 16 từ không trùng nhau khi bỏ dấu


def to_vocab(text):
    out = []
    for tok in text.replace(",", " ").replace(".", " ").split():
        if tok.isdigit():
            out += [DIGITS[int(d)] for d in tok]
        else:
            out.append(PLAIN.get(strip_accents(tok), tok.lower()))
    return " ".join(out)


def ask_score(prompt):
    while True:
        v = input(prompt).strip()
        if v in {"1", "2", "3", "4", "5"}:
            return int(v)
        print("  Nhập một số từ 1 đến 5.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listener", required=True, help="tên người nghe (không dấu, không cách)")
    ap.add_argument("--blind", default="audio_output/blind")
    ap.add_argument("--out", default="ratings.csv")
    args = ap.parse_args()

    files = sorted(Path(args.blind).glob("S*.wav"))
    if not files:
        raise SystemExit(f"Không thấy file nghe mù trong {args.blind}. Hãy chạy notebook trước.")
    random.shuffle(files)

    out = Path(args.out)
    rows = []
    if out.exists():
        with open(out, encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("listener") != args.listener]

    print(f"Người nghe: {args.listener} | {len(files)} file, thứ tự ngẫu nhiên.\n")
    for k, path in enumerate(files, 1):
        y, fs = sf.read(path)
        while True:
            print(f"[{k}/{len(files)}] Đang phát...")
            sd.play(y, fs); sd.wait()
            if input("  Nghe lại? [Enter = không, r = nghe lại] ").strip().lower() != "r":
                break
        heard = to_vocab(input("  Gõ lại câu bạn nghe được: "))
        nat = ask_score("  Độ tự nhiên (1-5): ")
        cont = ask_score("  Độ liền mạch giữa các từ (1-5): ")
        rows.append(dict(listener=args.listener, code=path.stem, heard_text=heard,
                         naturalness_1_5=nat, continuity_1_5=cont))
        print()

    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["listener", "code", "heard_text", "naturalness_1_5", "continuity_1_5"])
        w.writeheader()
        w.writerows(rows)
    print(f"Đã lưu {len(rows)} dòng vào {out}. Cảm ơn!")


if __name__ == "__main__":
    main()
