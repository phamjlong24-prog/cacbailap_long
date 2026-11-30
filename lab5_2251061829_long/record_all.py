"""Thu toàn bộ dữ liệu Lab 5 theo đúng thứ tự, chỉ cần chạy một lệnh:

    python record_all.py

Các bước (bước nào đã có file thì tự bỏ qua, nên chạy lại để tiếp tục nếu bị ngắt giữa chừng):
    1-3. spk01, spk02, spk03: mỗi người đọc 10 câu (6 enroll + 4 test), mỗi câu ghi 3.5 s
    4-5. noise fan, noise cafeteria: 12 s tiếng nền, KHÔNG ai nói
    6-7. source A, source B: hai NGƯỜI KHÁC NHAU, mỗi người nói liên tục 5 s
"""
import argparse
from pathlib import Path

import record_dataset as rd

OUT = Path("lab5_data")
STEPS = [
    ("speaker", "spk01", "Người nói 1 (chính bạn)", lambda: (OUT / "clean" / "spk01_test_04.wav")),
    ("speaker", "spk02", "Người nói 2 (một người khác)", lambda: (OUT / "clean" / "spk02_test_04.wav")),
    ("speaker", "spk03", "Người nói 3 (người khác nữa)", lambda: (OUT / "clean" / "spk03_test_04.wav")),
    ("noise", "fan", "Tiếng quạt / máy lạnh – bật quạt gần micro, KHÔNG ai nói", lambda: (OUT / "noise" / "fan.wav")),
    ("noise", "cafeteria", "Tiếng ồn kiểu quán ăn – nơi đông người / bật video ồn ào, KHÔNG nói vào micro", lambda: (OUT / "noise" / "cafeteria.wav")),
    ("source", "A", "Nguồn A – người nói 1 nói liên tục 5 s (đọc một đoạn văn bất kỳ)", lambda: (OUT / "separation" / "source_A.wav")),
    ("source", "B", "Nguồn B – một NGƯỜI KHÁC người A nói liên tục 5 s", lambda: (OUT / "separation" / "source_B.wav")),
]


def main():
    for k, (cmd, name, desc, done) in enumerate(STEPS, 1):
        if done().exists():
            print(f"[{k}/7] {desc}: đã có, bỏ qua.")
            continue
        print("\n" + "=" * 70)
        print(f"[{k}/7] {desc}")
        print("=" * 70)
        input("Sẵn sàng thì bấm Enter...")
        if cmd == "speaker":
            a = argparse.Namespace(out=str(OUT), name=name, enroll=6, test=4, seconds=3.5)
            rd.cmd_speaker(a)
        elif cmd == "noise":
            rd.cmd_noise(argparse.Namespace(out=str(OUT), name=name, seconds=12.0))
        else:
            rd.cmd_source(argparse.Namespace(out=str(OUT), name=name, seconds=5.0))
    print("\nXong toàn bộ 7 bước! Dữ liệu ở", OUT.resolve())


if __name__ == "__main__":
    main()
