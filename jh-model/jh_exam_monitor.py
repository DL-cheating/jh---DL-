"""
다인원(4~6명) 시험 감독 - 3번 담당 항목 실행 파일

칠판 위 정면 카메라 1대로 여러 명을 동시에 보면서 자리마다 판정합니다.
항목별 판정 규칙은 jh_rules/ 폴더에 있습니다.
  jh_rules/jh_absent.py        1) 자리비움 (0/1)
  jh_rules/jh_wrist_off.py     2) 손목 책상 위에 없음 (횟수)
  jh_rules/jh_touch_clothes.py 3) 옷(얼굴 밑) 만지기 (횟수)
  jh_rules/jh_objects.py       + 책상 위 물건 (시험지, 필기구, 수정도구)

먼저 jh_seat_setup.py 로 seats.json(책상 영역)과 seating.csv(수험번호)를 만들어야 합니다.

실행 예
    python jh_exam_monitor.py                       # 웹캠 0번 실시간
    python jh_exam_monitor.py --source mock.mp4     # 녹화 영상 분석
조작
    q / Esc / 창 X : 종료 → 결과 화면 + results/ 폴더에 결과 저장
    (키가 안 먹으면 같은 폴더에 STOP 이라는 빈 파일을 만들어도 종료)
    s : 현재 화면 저장 (saved_frames/)
녹화
    감독 화면이 results/video_시간.mp4 로 저장됨 (끄려면 --no-record)
"""

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jh_rules import jh_absent, jh_objects, jh_touch_clothes, jh_wrist_off  # noqa: E402
from jh_rules.jh_common import Episode, MoveCounter, assign, fmt, person_list  # noqa: E402

PREDICT_EVERY = 2     # 몇 프레임마다 AI를 돌릴지 (속도 조절)
OBJ_EVERY = 10        # 물건 인식은 무거워서 더 드물게
CLIP_PAD = 10         # 결과 영상 구간: 행동 앞뒤로 몇 초씩 (프론트 문서 기준)
REC_FPS = 10          # 웹캠 녹화 초당 장면 수
STOP_FILE = "STOP"    # 이 이름의 파일이 생기면 결과 저장 후 종료 (키가 안 먹을 때)

# 항목 목록: (키, 규칙 모듈, 기준 시간, 화면 표시 이름, 색)
ITEMS = [
    ("absent", jh_absent, jh_absent.ABSENT_SEC, "AWAY", (0, 0, 255)),
    ("touch", jh_touch_clothes, jh_touch_clothes.TOUCH_SEC, "TOUCH", (0, 255, 255)),
    ("wrist", jh_wrist_off, jh_wrist_off.WRIST_SEC, "HANDS OFF", (255, 0, 255)),
]


def load_seats(seats_path, seating_path):
    with open(seats_path, encoding="utf-8") as f:
        data = json.load(f)
    names = {}
    if os.path.exists(seating_path):
        with open(seating_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                names[row["seat_id"]] = (row.get("exam_no", "").strip(), row.get("name", "").strip())
    seats = []
    for s in data["seats"]:
        exam_no, name = names.get(s["id"], ("", ""))
        seats.append({**s, "exam_no": exam_no, "name": name,
                      "label": f"{s['id']}({exam_no})" if exam_no else s["id"]})
    return seats


def others_boxes(r, conf=0.3):
    """가장 넓은(카메라에 가장 가까운) 사람 = 나, 나머지 사람 박스 목록"""
    if r.boxes is None or len(r.boxes) == 0:
        return []
    bs = [b for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()) if c >= conf]
    if len(bs) <= 1:
        return []
    me = max(range(len(bs)), key=lambda i: bs[i][2] - bs[i][0])
    return [[int(v) for v in b] for i, b in enumerate(bs) if i != me]


def pixelate(img, b, block=20):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    small = cv2.resize(img[y1:y2, x1:x2], (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)))
    img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="웹캠 번호, 영상 파일, 또는 사진 파일")
    ap.add_argument("--seats", default="seats.json")
    ap.add_argument("--seating", default="seating.csv")
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--imgsz", type=int, default=1280, help="AI 입력 크기 (뒷줄이 작으면 크게)")
    ap.add_argument("--max-sec", type=float, default=0, help="이 시간(초) 뒤 자동 종료 (0 = 끄기 전까지)")
    ap.add_argument("--no-show", action="store_true", help="화면 없이 실행 (테스트용)")
    ap.add_argument("--blur-others", action="store_true",
                    help="노트북 혼자 테스트: 가장 가까운 사람(나)만 두고 다른 사람은 모자이크")
    ap.add_argument("--no-record", action="store_true", help="감독 화면 녹화 끄기")
    ap.add_argument("--no-objects", action="store_true", help="책상 위 물건 인식 끄기")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    seats = load_seats(args.seats, args.seating)
    log = []
    eps = {s["id"]: {key: Episode(s, mod.NAME, sec, log) for key, mod, sec, _, _ in ITEMS} for s in seats}
    tc = jh_touch_clothes
    moves = {s["id"]: MoveCounter(s, tc.MOVE_NAME, tc.MOVE_PRESS_SEC, tc.MOVE_RELEASE_SEC, log) for s in seats}
    obj_model = None
    if not args.no_objects and os.path.exists(jh_objects.WORLD_MODEL):
        obj_model = jh_objects.load()
        print("[물건 인식] 시험지, 필기구, 수정도구 켜짐")
    obj_sec = {s["id"]: {k: 0.0 for k in jh_objects.KINDS} for s in seats}
    objs, obj_last_t = [], None

    # 입력: 사진이면 같은 장면을 반복 재생, 영상·웹캠은 그대로
    still = None
    if os.path.isfile(args.source) and args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        still = cv2.imread(args.source)
        fps = 10.0
    else:
        cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
        if args.source.isdigit():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    live = args.source.isdigit()

    win = "exam_monitor  (q: quit, s: save frame)"
    if not args.no_show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 1280, 720)

    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    started_wall = time.time()
    started_str = time.strftime("%Y-%m-%d %H:%M:%S")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs("results", exist_ok=True)
    # 녹화: 화면에 보이는 그대로(블러, 자리 네모, 경고 포함) 저장. 웹캠은 실제 시간에 맞춰 REC_FPS로 기록
    writer, rec_fps, rec_next = None, (REC_FPS if live else fps), 0.0
    video_path = f"results/video_{stamp}.mp4"
    frame_idx, t = 0, 0.0
    zones, sk, blur_boxes = {}, None, []
    while True:
        if still is not None:
            frame = still.copy()
        else:
            ok, frame = cap.read()
            if not ok:
                break
        # 시간: 웹캠은 실제 시간, 영상·사진은 프레임 기준 시간 (분석 속도와 무관하게)
        t = time.time() - started_wall if live else frame_idx / fps
        if args.max_sec and t >= args.max_sec:
            break

        if frame_idx % PREDICT_EVERY == 0:
            r = model(frame, imgsz=args.imgsz, verbose=False)[0]
            sk = r.plot(boxes=False, labels=False)  # 관절 뼈대만 그림
            blur_boxes = others_boxes(r) if args.blur_others else []
            assigned = assign(person_list(r), seats)
            zones = {}
            for s in seats:
                p = assigned.get(s["id"])
                for key, mod, _, _, _ in ITEMS:
                    v = mod.judge(p, s)
                    eps[s["id"]][key].update(v, t)
                    if key == "touch":
                        moves[s["id"]].update(v, t)
                if p is not None:
                    zones[s["id"]] = jh_touch_clothes.zone(p, s)

        if obj_model is not None and frame_idx % OBJ_EVERY == 0:
            objs = jh_objects.detect(obj_model, frame, args.imgsz)
            dt = 0.0 if obj_last_t is None else t - obj_last_t
            obj_last_t = t
            for sid, kinds in jh_objects.by_seat(objs, seats).items():
                for k in kinds:
                    obj_sec[sid][k] += dt

        show = sk.copy() if sk is not None else frame.copy()
        for b in blur_boxes:
            pixelate(show, b)
            pixelate(frame, b)  # s 로 저장하는 사진에도 남지 않게
        jh_objects.draw(show, objs)
        alerts = []
        for s in seats:
            e = eps[s["id"]]
            active = [(name, color, key) for key, _, _, name, color in ITEMS if e[key].active]
            c = active[0][1] if active else (0, 200, 0)
            z, d = s["zone"], s["desk"]
            cv2.rectangle(show, (z[0], z[1]), (z[2], z[3]), c, 4 if active else 2)
            cv2.rectangle(show, (d[0], d[1]), (d[2], d[3]), (255, 160, 0), 1)
            if zones.get(s["id"]) is not None:
                tz = [int(v) for v in zones[s["id"]]]
                cv2.rectangle(show, (tz[0], tz[1]), (tz[2], tz[3]), (0, 255, 255), 1)
            cv2.putText(show, s["label"], (z[0] + 6, z[1] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
            cv2.putText(show, f"A{e['absent'].count} T{e['touch'].count}({moves[s['id']].count}) W{e['wrist'].count}",
                        (z[0] + 6, z[1] + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            for name, color, key in active:
                alerts.append((f"{s['label']} {name} {e[key].current(t):.0f}s", color))

        cv2.putText(show, fmt(t), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        for i, (msg, c) in enumerate(alerts[:6]):
            cv2.putText(show, msg, (20, 90 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, c, 3)

        if not args.no_record:
            if writer is None:
                writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), rec_fps,
                                         (show.shape[1], show.shape[0]))
            if live:
                while rec_next <= t:  # 처리 속도가 느려도 영상 길이 = 실제 시간
                    writer.write(show)
                    rec_next += 1.0 / rec_fps
            else:
                writer.write(show)

        if not args.no_show:
            cv2.imshow(win, show)
            delay = 1 if (live or still is None) else int(1000 / fps)
            k = cv2.waitKey(delay) & 0xFF
            closed = frame_idx > 5 and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1
            if k in (ord("q"), ord("Q"), 27) or closed or os.path.exists(STOP_FILE):
                break  # q / Esc / 창 X / STOP 파일 → 결과 저장 후 종료
            if k == ord("s"):
                os.makedirs("saved_frames", exist_ok=True)
                cv2.imwrite(f"saved_frames/{int(time.time())}.jpg", frame)
        frame_idx += 1

    if still is None:
        cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    # ===== 결과 정리 =====
    for s in seats:
        for e in eps[s["id"]].values():
            e.close(t)
        moves[s["id"]].close()

    def clock(mmss):
        """경과 시간(mm:ss) → 실제 시각 HH:MM:SS (웹캠일 때만, 영상은 빈칸)"""
        if not live:
            return ""
        m, sec_ = mmss.split(":")
        return time.strftime("%H:%M:%S", time.localtime(started_wall + int(m) * 60 + int(sec_)))

    def mmss(x):
        m, sec_ = x.split(":")
        return int(m) * 60 + int(sec_)

    dur = t
    summary = []
    for s in seats:
        e = eps[s["id"]]
        summary.append({
            "seat_id": s["id"], "exam_no": s["exam_no"], "name": s["name"],
            "absent": 1 if e["absent"].count > 0 else 0,
            "absent_count": e["absent"].count, "absent_sec": round(e["absent"].total, 1),
            "wrist_off_count": e["wrist"].count, "wrist_off_sec": round(e["wrist"].total, 1),
            "touch_count": e["touch"].count, "touch_sec": round(e["touch"].total, 1),
            "touch_moves": moves[s["id"]].count,
            "objects_sec": {k: round(v, 1) for k, v in obj_sec[s["id"]].items()} if obj_model else None,
        })

    with open(f"results/summary_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump({"start": started_str, "duration_sec": round(t, 1), "source": args.source,
                   "seats": summary}, f, ensure_ascii=False, indent=2)
    with open(f"results/events_{stamp}.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        # 영상 구간 위치: 녹화 파일 이름 + 행동 시작 10초 전 ~ 끝 10초 후 (프론트 결과 리포트 재생용)
        vname = os.path.basename(video_path) if writer is not None else ""
        wr.writerow(["seat_id", "exam_no", "event", "start", "end", "sec", "clock_start", "clock_end",
                     "video", "clip_start", "clip_end"])
        wr.writerows([row + [clock(row[3]), clock(row[4]), vname,
                             fmt(max(0, mmss(row[3]) - CLIP_PAD)), fmt(min(dur, mmss(row[4]) + CLIP_PAD))]
                      for row in log])

    print("\n================ 결과 ================")
    print(f"시작 {started_str}, 길이 {fmt(t)}")
    print("자리   수험번호      자리비움(0/1)  손목 책상 밖  옷 만지기 / 동작(반복)")
    for r in summary:
        print(f"{r['seat_id']:<6}{r['exam_no'] or '-':<12}"
              f"{r['absent']} ({r['absent_sec']:.0f}s)      "
              f"{r['wrist_off_count']}회 ({r['wrist_off_sec']:.0f}s)    "
              f"{r['touch_count']}회 ({r['touch_sec']:.0f}s) / 동작 {r['touch_moves']}회")
    if obj_model:
        print("물건이 보인 시간(초)  시험지 / 필기구 / 수정도구")
        for r in summary:
            o = r["objects_sec"]
            print(f"{r['seat_id']:<6}" + " / ".join(f"{o[k]:.0f}" for k in jh_objects.KINDS))
    print(f"저장: results/summary_{stamp}.json, results/events_{stamp}.csv")
    if writer is not None:
        print(f"녹화: {video_path}")

    if not args.no_show:
        en = {mod.NAME: name for _, mod, _, name, _ in ITEMS}
        ec = {mod.NAME: color for _, mod, _, _, color in ITEMS}
        en[tc.MOVE_NAME], ec[tc.MOVE_NAME] = "TOUCH MOVE", (0, 200, 200)
        per_col, cols = 18, 2
        shown_ev = log[: per_col * cols]
        ev_rows = min(len(shown_ev), per_col)
        H = 170 + 45 * len(summary) + 60 + 30 * max(ev_rows, 1) + 50
        board = np.full((H, 1400, 3), 30, dtype=np.uint8)
        title = f"RESULT   {started_str} ~ {time.strftime('%H:%M:%S') if live else ''}   ({fmt(t)})"
        cv2.putText(board, title, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        cv2.putText(board, "Seat   ExamNo        Away   HandsOff   Touch(moves)", (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (180, 180, 180), 2)
        for i, r in enumerate(summary):
            row = (f"{r['seat_id']:<6} {(r['exam_no'] or '-'):<12}  {r['absent']:>3}   "
                   f"{r['wrist_off_count']:>8}   {r['touch_count']:>5}({r['touch_moves']})")
            flag = r["absent"] or r["touch_count"] or r["wrist_off_count"]
            cv2.putText(board, row, (30, 145 + 45 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (80, 80, 255) if flag else (200, 255, 200), 2)
        y0 = 145 + 45 * len(summary) + 30
        hdr = "EVENTS   seat  event        elapsed (clock)            sec"
        cv2.putText(board, hdr, (30, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 2)
        if not log:
            cv2.putText(board, "no events", (30, y0 + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
        for i, row in enumerate(shown_ev):
            sid, _, kind, a, b, dur = row[:6]
            ck = f" ({clock(a)}~{clock(b)})" if live else ""
            txt = f"{sid:<4} {en.get(kind, kind):<10} {a}~{b}{ck}  {dur:.1f}s"
            x, y = 30 + 680 * (i // per_col), y0 + 32 + 30 * (i % per_col)
            cv2.putText(board, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ec.get(kind, (255, 255, 255)), 1)
        if len(log) > len(shown_ev):
            cv2.putText(board, f"+{len(log) - len(shown_ev)} more -> results/events_{stamp}.csv",
                        (30, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
        cv2.imshow("result  (any key to close)", board)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
