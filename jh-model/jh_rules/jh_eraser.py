"""
지우개 등록 (내 지우개 사진 몇 장으로 알아보게 하기)

왜     : YOLO-World 에 'eraser' 라고만 알려 주면 웹캠에서 한 번도 못 찾음 (12/10)
방법   : 캠에 지우개를 보여 주고 박스를 몇 번 그려 '참고 사진'으로 저장
         → 감독 중 물건 후보(작은 물체, 상자 등)를 CLIP(사진끼리 닮은 정도를 재는 모델)로
           참고 사진과 비교해서 충분히 닮았으면 '수정도구'로 셈
주의   : 새로 학습하는 게 아니라 '내 지우개와 닮았는지' 비교만 함 → 다른 지우개는 못 알아볼 수 있음
         참고 사진은 eraser_refs/ 에만 저장 (GitHub 에 안 올림)

등록   : jh-model 폴더에서  python -m jh_rules.jh_eraser
         SPACE = 화면 멈춤 → 같은 창에서 지우개에 박스 드래그 → Enter 저장 (c 취소)
         3~6번 (각도·위치를 바꿔 가며)
         q / Esc = 끝 → eraser_refs/refs.npz 저장
"""

import os

import cv2
import numpy as np

REF_DIR = "eraser_refs"
REF_FILE = os.path.join(REF_DIR, "refs.npz")
CLIP_W = os.path.join("weights", "clip", "ViT-B-32.pt")

_clip = None


def _model():
    global _clip
    if _clip is None:
        import clip
        import torch
        from PIL import Image

        m, pre = clip.load(CLIP_W if os.path.exists(CLIP_W) else "ViT-B/32", device="cpu")
        m.eval()
        _clip = (m, pre, torch, Image)
    return _clip


def embed(crops):
    """BGR 사진 여러 장 → 길이 1로 맞춘 특징 벡터 (n, 512)"""
    m, pre, torch, Image = _model()
    x = torch.stack([pre(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops])
    with torch.no_grad():
        e = m.encode_image(x).float()
    e = e / e.norm(dim=-1, keepdim=True)
    return e.numpy()


def crop(frame, b, pad=0.15):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = b
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    return frame[y1:y2, x1:x2]


class Verifier:
    def __init__(self, path=REF_FILE):
        d = np.load(path)
        self.E, self.thr = d["emb"], float(d["thr"])

    def scores(self, frame, boxes):
        cs = [crop(frame, b) for b in boxes]
        ok = [i for i, c in enumerate(cs) if c.size and min(c.shape[:2]) >= 8]
        out = [0.0] * len(boxes)
        if ok:
            sims = embed([cs[i] for i in ok]) @ self.E.T
            for i, s in zip(ok, sims.max(axis=1)):
                out[i] = float(s)
        return out


def load():
    return Verifier() if os.path.exists(REF_FILE) else None


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-6)


def register():
    os.makedirs(REF_DIR, exist_ok=True)
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    win = "eraser  (SPACE: freeze / drag box / Enter: save / q: done)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    drag = {"p0": None, "p1": None, "down": False}

    def on_mouse(ev, x, y, flags, _):
        if ev == cv2.EVENT_LBUTTONDOWN:
            drag.update(p0=(x, y), p1=(x, y), down=True)
        elif ev == cv2.EVENT_MOUSEMOVE and drag["down"]:
            drag["p1"] = (x, y)
        elif ev == cv2.EVENT_LBUTTONUP:
            drag.update(p1=(x, y), down=False)

    cv2.setMouseCallback(win, on_mouse)
    pos, neg, rng = [], [], np.random.default_rng(0)
    frozen = None
    while True:
        if frozen is None:
            ok, f = cap.read()
            if not ok:
                break
            show = f.copy()
            msg = f"ERASER {len(pos)} shots - SPACE: freeze, q: done (3~6 shots)"
        else:
            f = frozen
            show = f.copy()
            if drag["p0"] and drag["p1"]:
                cv2.rectangle(show, drag["p0"], drag["p1"], (0, 255, 0), 3)
            msg = "drag a box on the eraser -> Enter: save / c: cancel"
        cv2.putText(show, msg, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        cv2.imshow(win, show)
        k = cv2.waitKey(15) & 0xFF
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if frozen is None:
            if k in (ord("q"), ord("Q"), 27):
                break
            if k == 32:
                frozen = f.copy()
                drag.update(p0=None, p1=None, down=False)
            continue
        if k in (ord("c"), ord("C"), 27):
            frozen = None
            continue
        if k not in (13, 10, 32):
            continue
        if not (drag["p0"] and drag["p1"]):
            continue
        (x1, y1), (x2, y2) = drag["p0"], drag["p1"]
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        w, h = x2 - x1, y2 - y1
        frozen = None
        if w < 6 or h < 6:
            continue
        b = [x1, y1, x2, y2]
        pos.append(crop(f, b))
        cv2.imwrite(os.path.join(REF_DIR, f"pos_{len(pos)}.jpg"), pos[-1])
        H, W = f.shape[:2]
        for _ in range(40):  # 같은 화면의 다른 곳 = '지우개 아님' 예시
            nx, ny = rng.integers(0, max(1, W - w)), rng.integers(0, max(1, H - h))
            nb = [int(nx), int(ny), int(nx + w), int(ny + h)]
            if _iou(nb, b) < 0.05:
                neg.append(crop(f, nb))
            if len(neg) >= 8 * len(pos):
                break
        print(f"[지우개] {len(pos)}장 저장")
    cap.release()
    cv2.destroyAllWindows()
    if len(pos) < 2:
        print("[지우개] 2장 이상 필요해요. 저장하지 않음")
        return
    print("[지우개] 비교 기준 계산 중...")
    P, N = embed(pos), embed(neg)
    pp = P @ P.T
    np.fill_diagonal(pp, -1)
    pos_s = pp.max(axis=1)              # 지우개끼리 닮은 정도
    neg_s = (N @ P.T).max(axis=1)        # 지우개 아닌 곳이 지우개와 닮은 정도
    thr = float(np.clip(max(np.percentile(neg_s, 98) + 0.01, (pos_s.mean() + neg_s.max()) / 2), 0.7, 0.95))
    np.savez(REF_FILE, emb=P, thr=thr)
    print(f"[지우개] 지우개끼리 닮음 평균 {pos_s.mean():.3f} (최소 {pos_s.min():.3f})")
    print(f"[지우개] 다른 곳과 닮음 최대 {neg_s.max():.3f}")
    print(f"[지우개] 기준 {thr:.3f} 이상이면 지우개로 봄 → {REF_FILE}")
    if pos_s.min() < thr:
        print("[지우개] 주의: 일부 사진은 기준보다 낮아요. 각도를 바꿔 몇 장 더 찍으면 좋아요.")


if __name__ == "__main__":
    register()
