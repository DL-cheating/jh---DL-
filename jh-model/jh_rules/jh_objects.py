"""
책상 위 물건 인식 (시험지, 필기구, 수정테이프)

방법   : YOLO-World (글자로 찾을 물건을 알려 주면 학습 없이 찾는 모델)
출력   : 자리별로 각 물건이 보인 시간(초) → 결과 파일에 기록, 화면에 박스 표시
주의   : 노트는 '시험지'로 봄. 펜·수정테이프처럼 작은 물건은 놓칠 수 있음 (확인 필요)
"""

import cv2

WORLD_MODEL = "yolov8s-worldv2.pt"
OBJ_CONF = 0.15     # 임의값. 너무 낮으면 엉뚱한 것도 잡고, 높으면 작은 물건을 놓침

# 모델에 줄 영어 이름 → 우리 물건 이름
PROMPTS = {
    "paper": "exam_paper",
    "notebook": "exam_paper",
    "book": "exam_paper",
    "document": "exam_paper",
    "pen": "pen",
    "pencil": "pen",
    "correction tape": "correction_tape",
}
KINDS = ["exam_paper", "pen", "correction_tape"]
SHOW = {"exam_paper": ("EXAM PAPER", (255, 255, 255)),
        "pen": ("PEN", (0, 165, 255)),
        "correction_tape": ("TAPE", (255, 0, 0))}


def load(path=WORLD_MODEL):
    from ultralytics import YOLO

    m = YOLO(path)
    m.set_classes(list(PROMPTS))
    return m


def detect(model, frame, imgsz=1280):
    """[(물건 이름, conf, [x1,y1,x2,y2]), ...]"""
    r = model(frame, imgsz=imgsz, conf=OBJ_CONF, verbose=False)[0]
    out = []
    if r.boxes is None:
        return out
    names = list(PROMPTS)
    for c, cf, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xyxy.cpu().numpy()):
        kind, box = PROMPTS[names[int(c)]], [int(v) for v in b]
        if any(k == kind and _iou(box, ob) > 0.6 for k, _, ob in out):
            continue  # 같은 물건을 이름만 달리 두 번 찾은 경우 (pen / pencil)
        out.append((kind, float(cf), box))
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
