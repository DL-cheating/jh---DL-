"""
좌석 등록 도구 (시험 시작 전 1번 실행)

카메라 화면(또는 사진·영상)에서 책상마다 영역을 정해 seats.json 으로 저장합니다.
같이 seating.csv (자리번호 ↔ 수험번호 배치도) 틀도 만들어 줍니다.

실행 예
    python jh_seat_setup.py                     # 웹캠 0번 화면에서 직접 그리기
    python jh_seat_setup.py --source class.jpg  # 사진에서 그리기
    python jh_seat_setup.py --auto              # AI가 앉은 사람 위치로 자동 생성 (확인 후 저장)

직접 그리기 조작
    마우스 드래그 : 책상 영역(책상 윗면) 그리기 → 자리 1, 2, 3 ... 순서로 번호가 붙음
    u : 마지막 자리 지우기
    s : 저장하고 종료
    q : 저장하지 않고 종료

자리 영역(zone)은 책상 영역 위쪽으로 자동으로 넓혀 만듭니다.
(칠판 위 정면 카메라에서는 앉은 사람의 상반신이 책상 위쪽에 찍히기 때문)
"""

import argparse
import csv
import json
import os

import cv2
import numpy as np

ZONE_UP = 1.0      # 자리 영역을 책상 위로 '책상 너비 x 이 값' 만큼 올림
ZONE_SIDE = 0.10   # 자리 영역을 좌우로 '책상 너비 x 이 값' 만큼 넓힘
STAND_RATIO = 1.8  # 박스 높이가 너비의 이 배 이상이고 발목이 보이면 '서 있음'


def zone_from_desk(desk, w, h):
    x1, y1, x2, y2 = desk
    dw = x2 - x1
    zx1 = max(0, int(x1 - ZONE_SIDE * dw))
    zx2 = min(w - 1, int(x2 + ZONE_SIDE * dw))
    zy1 = max(0, int(y1 - ZONE_UP * dw))
    return [zx1, zy1, zx2, int(y2)]


def grab_frame(source):
    if os.path.isfile(source) and source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        return cv2.imread(source)
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    frame = None
    for _ in range(15):  # 카메라가 밝기를 맞출 시간
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    return frame


def auto_desks(frame, model_path, conf=0.5):
    """앉은 사람의 어깨·손목 위치로 책상 영역을 대략 추정"""
    from ultralytics import YOLO

    r = YOLO(model_path)(frame, imgsz=1280, verbose=False)[0]
    desks = []
    if r.boxes is None:
        return desks
    for i, c in enumerate(r.boxes.conf.cpu().numpy()):
        if c < conf:
            continue
        x1, y1, x2, y2 = r.boxes.xyxy[i].cpu().numpy()
        kxy = r.keypoints.xy[i].cpu().numpy()
        kc = r.keypoints.conf[i].cpu().numpy()
        if (y2 - y1) > STAND_RATIO * (x2 - x1) and max(kc[15], kc[16]) >= 0.5:
            continue  # 키가 길고 발목까지 보이면 서 있는 사람(감독관 등) → 자리로 만들지 않음
        bh = y2 - y1
        # 책상 윗면: 손목이 보이면 손목 높이, 아니면 사람 박스 아래쪽 1/3
        wr = [kxy[k][1] for k in (9, 10) if kc[k] >= 0.5]
        top = min(wr) - 0.05 * bh if wr else y2 - bh / 3
        desks.append([int(x1), int(top), int(x2), int(y2 + 0.05 * bh)])

    # 위쪽 줄(뒷줄)부터, 같은 줄은 왼쪽부터 번호
    if desks:
        hs = np.median([d[3] - d[1] for d in desks])
        desks.sort(key=lambda d: (d[1] + d[3]) / 2)
        rows, cur = [], [desks[0]]
        for d in desks[1:]:
            if abs((d[1] + d[3]) / 2 - (cur[-1][1] + cur[-1][3]) / 2) < hs:
                cur.append(d)
            else:
                rows.append(cur)
                cur = [d]
        rows.append(cur)
        desks = [d for row in rows for d in sorted(row, key=lambda d: d[0])]
    return desks


def draw(frame, desks):
    h, w = frame.shape[:2]
    img = frame.copy()
    for i, d in enumerate(desks):
        z = zone_from_desk(d, w, h)
        cv2.rectangle(img, (z[0], z[1]), (z[2], z[3]), (0, 200, 0), 2)
        cv2.rectangle(img, (d[0], d[1]), (d[2], d[3]), (255, 160, 0), 2)
        cv2.putText(img, f"S{i + 1}", (z[0] + 6, z[1] + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 3)
    cv2.putText(img, "drag: desk   u: undo   s: save   q: quit", (20, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="웹캠 번호, 영상 파일, 또는 사진 파일")
    ap.add_argument("--out", default="seats.json")
    ap.add_argument("--seating", default="seating.csv")
    ap.add_argument("--auto", action="store_true", help="AI로 자동 생성")
    ap.add_argument("--model", default="yolo11n-pose.pt")
    ap.add_argument("--no-show", action="store_true", help="화면 없이 자동 생성만 (테스트용)")
    args = ap.parse_args()

    frame = grab_frame(args.source)
    if frame is None:
        raise SystemExit("화면을 가져오지 못했어요. --source 를 확인하세요.")
    h, w = frame.shape[:2]

    desks = auto_desks(frame, args.model) if args.auto else []
    if args.auto:
        print(f"[자동] 앉은 사람 {len(desks)}명 → 자리 {len(desks)}개 생성")

    if not args.no_show:
        state = {"start": None, "cur": None}

        def on_mouse(ev, x, y, flags, _):
            if ev == cv2.EVENT_LBUTTONDOWN:
                state["start"] = (x, y)
            elif ev == cv2.EVENT_MOUSEMOVE and state["start"]:
                state["cur"] = (x, y)
            elif ev == cv2.EVENT_LBUTTONUP and state["start"]:
                (x0, y0), (x1, y1) = state["start"], (x, y)
                if abs(x1 - x0) > 10 and abs(y1 - y0) > 10:
                    desks.append([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)])
                state["start"] = state["cur"] = None

        win = "seat_setup"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, min(w, 1600), int(min(w, 1600) * h / w))
        cv2.setMouseCallback(win, on_mouse)
        while True:
            img = draw(frame, desks)
            if state["start"] and state["cur"]:
                cv2.rectangle(img, state["start"], state["cur"], (0, 255, 255), 2)
            cv2.imshow(win, img)
            k = cv2.waitKey(20) & 0xFF
            if k == ord("u") and desks:
                desks.pop()
            elif k == ord("q"):
                cv2.destroyAllWindows()
                print("저장하지 않고 종료했어요.")
                return
            elif k == ord("s"):
                break
        cv2.destroyAllWindows()

    seats = [{"id": f"S{i + 1}", "desk": d, "zone": zone_from_desk(d, w, h)} for i, d in enumerate(desks)]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"frame_size": [w, h], "seats": seats}, f, ensure_ascii=False, indent=2)
    cv2.imwrite(os.path.splitext(args.out)[0] + "_preview.jpg", draw(frame, desks))
    print(f"[저장] {args.out}  (자리 {len(seats)}개)")

    # 배치도 틀: 이미 있으면 건드리지 않음
    if not os.path.exists(args.seating):
        with open(args.seating, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["seat_id", "exam_no", "name"])
            for s in seats:
                wr.writerow([s["id"], "", ""])
        print(f"[저장] {args.seating}  ← 수험번호를 채워 주세요")


if __name__ == "__main__":
    main()
