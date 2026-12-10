"""
저장된 결과 다시 보기 (결과 창)

results/summary_*.json + results/events_*.csv 로 감독 종료 때와 같은 결과 창을 다시 띄웁니다.
결과 창 그림은 results/board_*.png 로도 저장됩니다.

실행 예
    python jh_show_result.py                 # 가장 최근 결과
    python jh_show_result.py 20261210_152344 # 특정 결과 (파일 이름의 시간 부분)
    python jh_show_result.py --no-show       # 창 없이 그림만 저장
"""

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np

EN = {"자리비움": ("AWAY", (0, 0, 255)), "손목 책상 밖": ("HANDS OFF", (255, 0, 255)),
      "옷 만지기": ("TOUCH", (0, 255, 255)), "옷 만지기 동작": ("TOUCH MOVE", (0, 200, 200))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stamp", nargs="?", default="", help="결과 파일 이름의 시간 부분 (비우면 가장 최근)")
    ap.add_argument("--dir", default="results")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.stamp:
        stamp = args.stamp
    else:
        files = sorted(glob.glob(os.path.join(args.dir, "summary_*.json")), key=os.path.getmtime)
        if not files:
            raise SystemExit("results/ 에 결과가 없어요.")
        stamp = os.path.basename(files[-1])[len("summary_"):-len(".json")]
    with open(os.path.join(args.dir, f"summary_{stamp}.json"), encoding="utf-8") as f:
        sm = json.load(f)
    with open(os.path.join(args.dir, f"events_{stamp}.csv"), encoding="utf-8-sig") as f:
        ev = sorted(csv.DictReader(f), key=lambda r: (r["start"], r["seat_id"]))

    seats = sm["seats"]
    per_col, cols = 20, 3
    rows = min(len(ev), per_col)
    H = 170 + 45 * len(seats) + 60 + 28 * max(rows, 1) + 50
    W = 1900
    b = np.full((H, W, 3), 30, dtype=np.uint8)
    dur = sm.get("duration_sec", 0)
    cv2.putText(b, f"RESULT   {sm.get('start', '')}   ({int(dur // 60):02d}:{int(dur % 60):02d})",
                (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(b, "Seat   ExamNo        Away   HandsOff   Touch(moves)", (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 180, 180), 2)
    for i, r in enumerate(seats):
        row = (f"{r['seat_id']:<6} {(r['exam_no'] or '-'):<12}  {r['absent']:>3}   "
               f"{r['wrist_off_count']:>8}   {r['touch_count']:>5}({r.get('touch_moves', '-')})")
        flag = r["absent"] or r["touch_count"] or r["wrist_off_count"]
        cv2.putText(b, row, (30, 145 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (80, 80, 255) if flag else (200, 255, 200), 2)

    y0 = 145 + 45 * len(seats) + 30
    cv2.putText(b, "EVENTS   seat  event        elapsed (clock)            sec", (30, y0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2)
    shown = ev[: per_col * cols]
    for i, r in enumerate(shown):
        name, c = EN.get(r["event"], (r["event"], (255, 255, 255)))
        ck = f" ({r.get('clock_start', '')}~{r.get('clock_end', '')})" if r.get("clock_start") else ""
        txt = f"{r['seat_id']:<4} {name:<10} {r['start']}~{r['end']}{ck}  {float(r['sec']):.1f}s"
        x, y = 30 + 620 * (i // per_col), y0 + 32 + 28 * (i % per_col)
        cv2.putText(b, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 1)
    if len(ev) > len(shown):
        cv2.putText(b, f"+{len(ev) - len(shown)} more -> events_{stamp}.csv", (30, H - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    out = os.path.join(args.dir, f"board_{stamp}.png")
    cv2.imwrite(out, b)
    print(f"[결과 창] {out}")
    if not args.no_show:
        win = "result  (any key to close)"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, min(W, 1600), min(H, 900))
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
        cv2.imshow(win, b)
        while cv2.waitKey(100) == -1 and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
