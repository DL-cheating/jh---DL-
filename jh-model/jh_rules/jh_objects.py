"""
책상 위 물건 인식 (시험지, 필기구, 수정도구)

방법   : YOLO-World (글자로 찾을 물건을 알려 주면 학습 없이 찾는 모델)
출력   : 자리별로 각 물건이 보인 시간(초) → 결과 파일에 기록, 화면에 박스 표시
주의   : 노트는 '시험지'로 봄. 샤프·볼펜은 구분하지 않고 '필기구' 하나로 셈
         수정테이프·지우개는 '수정도구' 하나로 셈
         (지우개는 웹캠 테스트(12/10)에서 한 번도 안 잡힘 → 잘 안 잡히면 직접 학습 필요)
오탐   : 휴대폰·지갑·상자를 시험지로 잘못 잡던 문제 → 이 물건들도 함께 찾게 해서
         (헷갈림 방지용, 결과에는 안 셈) 같은 자리에서는 더 맞는 이름 하나만 남김

혼자 확인: jh-model 폴더에서 python -m jh_rules.jh_objects   (캠으로 물건만 인식, q로 끝)
"""

import cv2

WORLD_MODEL = "yolov8s-worldv2.pt"
OBJ_CONF = 0.15     # 임의값. 너무 낮으면 엉뚱한 것도 잡고, 높으면 작은 물건을 놓침

# 모델에 줄 영어 이름 → 우리 물건 이름 (None = 헷갈림 방지용, 결과에 안 셈)
PROMPTS = {
    "paper": "exam_paper",
    "notebook": "exam_paper",
    "document": "exam_paper",
    "mechanical pencil": "pen",
    "pencil": "pen",
    "ballpoint pen": "pen",
    "pen": "pen",
    "correction tape": "correction",
    "eraser": "correction",
    "rubber eraser": "eraser?",
    "small white object": "eraser?",
    "cell phone": None,
    "smartphone": None,
    "wallet": None,
    "box": None,
    "laptop": None,
    "keyboard": None,
}
KINDS = ["exam_paper", "pen", "correction"]
SHOW = {"exam_paper": ("EXAM PAPER", (255, 255, 255)),
        "pen": ("PEN", (0, 165, 255)),
        "correction": ("CORRECTION", (255, 0, 0))}


CAND_CONF = 0.05    # 지우개 후보는 더 낮은 확신도까지 보고, 등록한 지우개 사진과 비교해서 거름
CAND_MAX = 8        # 한 화면에서 비교할 후보 최대 수 (CPU 부담)
ERASER = None       # jh_eraser.Verifier (지우개를 등록했을 때만)


def load(path=WORLD_MODEL):
    global ERASER
    from ultralytics import YOLO

    from . import jh_eraser

    m = YOLO(path)
    m.set_classes(list(PROMPTS))
    ERASER = jh_eraser.load()
    if ERASER is not None:
        print(f"[물건 인식] 등록한 지우개 사진 {len(ERASER.E)}장으로 지우개 확인 (기준 {ERASER.thr:.2f})")
    return m


def detect(model, frame, imgsz=1280):
    """[(물건 이름, conf, [x1,y1,x2,y2]), ...]"""
    # agnostic_nms: 한 물건에 이름이 여러 개 붙으면 가장 확실한 이름 하나만 (휴대폰 vs 시험지)
    low = CAND_CONF if ERASER is not None else OBJ_CONF
    r = model(frame, imgsz=imgsz, conf=low, agnostic_nms=True, verbose=False)[0]
    out = []
    if r.boxes is None:
        return out
    names = list(PROMPTS)
    H, W = frame.shape[:2]
    cands = []
    for c, cf, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
        kind, box = PROMPTS[names[int(c)]], [int(v) for v in b]
        small = (box[2] - box[0]) * (box[3] - box[1]) < 0.04 * W * H
        if ERASER is not None and small and kind in (None, "eraser?", "correction"):
            cands.append((float(cf), box))  # 지우개일 수도 있는 작은 물체 → 사진 비교
        if kind in (None, "eraser?") or cf < OBJ_CONF:
            continue  # 휴대폰 등: 시험지로 잘못 잡히지 않게 찾기만 하고 버림
        if any(k == kind and _iou(box, ob) > 0.6 for k, _, ob in out):
            continue  # 같은 물건을 이름만 달리 두 번 찾은 경우 (pen / pencil)
        out.append((kind, float(cf), box))
    if cands:
        cands = sorted(cands, key=lambda x: -x[0])[:CAND_MAX]
        for sim, (_, box) in zip(ERASER.scores(frame, [b for _, b in cands]), cands):
            if sim >= ERASER.thr and not any(k == "correction" and _iou(box, ob) > 0.3 for k, _, ob in out):
                out.append(("correction", sim, box))
    return out


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def by_seat(objs, seats):
    """물건 박스 가운데가 들어 있는 자리에 배정 → {seat_id: set(물건 이름)}"""
    res = {s["id"]: set() for s in seats}
    for kind, _, b in objs:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for s in seats:
            z = s["zone"]
            if z[0] <= cx <= z[2] and z[1] <= cy <= z[3]:
                res[s["id"]].add(kind)
                break
    return res


def draw(img, objs):
    for kind, cf, b in objs:
        name, c = SHOW[kind]
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), c, 2)
        cv2.putText(img, f"{name} {cf:.2f}", (b[0], max(20, b[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)


if __name__ == "__main__":
    # 캠으로 물건 인식만 확인: 화면에 박스, 끝나면 물건별로 보인 비율
    import time

    m = load()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    seen, n, t0 = {k: 0 for k in KINDS}, 0, time.time()
    win = "objects  (q / Esc to stop)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        objs = detect(m, f)
        n += 1
        for k in {k for k, _, _ in objs}:
            seen[k] += 1
        draw(f, objs)
        cv2.putText(f, f"{time.time() - t0:5.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.imshow(win, f)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cap.release()
    cv2.destroyAllWindows()
    print(f"화면 {n}장 중 물건이 보인 비율")
    for k in KINDS:
        print(f"  {SHOW[k][0]:<11} {seen[k]:>4}장  ({100 * seen[k] / max(n, 1):.0f}%)")
