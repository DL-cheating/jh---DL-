"""공통: 관절 번호, 사람 목록 만들기, 자리 배정, 횟수 세기"""

import numpy as np

PERSON_CONF = 0.5   # 이 확률 이상인 사람만 사용
KP_CONF = 0.5       # 이 확률 이상인 관절만 '보임'
STAND_RATIO = 1.8   # 박스 높이가 너비의 이 배 이상이고 발목이 보이면 '서 있음'

# COCO 관절 번호
NOSE = 0
L_SH, R_SH = 5, 6
L_WR, R_WR = 9, 10
L_ANK, R_ANK = 15, 16


def fmt(sec):
    """시험 시작 후 경과 시간 → mm:ss"""
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def inside(pt, r):
    return r[0] <= pt[0] <= r[2] and r[1] <= pt[1] <= r[3]


GAP_SEC = 1.0   # 조건이 이 시간보다 짧게 끊기면 같은 행동이 이어진 것으로 봄 (관절 깜빡임 대비, 임의값)


class Episode:
    """조건이 min_sec 이상 이어지면 1회로 세고, 시작·끝을 기록.
    GAP_SEC 보다 짧게 끊긴 건 무시 (한두 장면 관절을 놓쳐도 1회가 2회로 쪼개지지 않게)"""

    def __init__(self, seat, kind, min_sec, log):
        self.seat, self.kind, self.min_sec, self.log = seat, kind, min_sec, log
        self.since = None
        self.last_true = None
        self.active = False
        self.count = 0
        self.total = 0.0

    def update(self, cond, t):
        if cond:
            if self.since is None:
                self.since = t
            self.last_true = t
            if not self.active and t - self.since >= self.min_sec:
                self.active = True
                self.count += 1
                print(f"[{fmt(t)}] {self.seat['label']}  {self.kind} 시작 ({self.count}회째)")
        elif self.since is not None and t - self.last_true < GAP_SEC:
            return  # 잠깐 끊김 → 계속 이어지는 것으로
        else:
            self.close(self.last_true if self.last_true is not None else t)

    def close(self, t):
        if self.active:
            dur = t - self.since
            self.total += dur
            self.log.append([self.seat["id"], self.seat["exam_no"], self.kind,
                             fmt(self.since), fmt(t), round(dur, 1)])
            print(f"[{fmt(t)}] {self.seat['label']}  {self.kind} 끝 ({dur:.1f}초)")
        self.since, self.last_true, self.active = None, None, False

    def current(self, t):
        return t - self.since if self.active else 0.0


class MoveCounter:
    """반복 동작 세기: 손이 영역에 '들어왔다 떨어진' 횟수.
    press_sec 이상 들어와 있으면 1회, release_sec 이상 떨어져야 다음 회를 셀 수 있음.
    (release_sec 보다 짧게 떨어진 건 관절 깜빡임으로 보고 같은 동작으로 봄)"""

    def __init__(self, seat, kind, press_sec, release_sec, log):
        self.seat, self.kind, self.log = seat, kind, log
        self.press_sec, self.release_sec = press_sec, release_sec
        self.since = self.last_in = None
        self.pressed = False
        self.count = 0

    def update(self, cond, t):
        if cond:
            if self.since is None:
                self.since = t
            self.last_in = t
            if not self.pressed and t - self.since >= self.press_sec:
                self.pressed = True
                self.count += 1
        elif self.since is not None and t - self.last_in >= self.release_sec:
            self.close()

    def close(self, t=None):
        if self.pressed:
            dur = self.last_in - self.since
            self.log.append([self.seat["id"], self.seat["exam_no"], self.kind,
                             fmt(self.since), fmt(self.last_in), round(dur, 1)])
        self.since = self.last_in = None
        self.pressed = False


def person_list(r):
    """YOLO pose 결과 → 앉은 사람 목록 (서 있는 사람 제외)"""
    out = []
    if r.boxes is None or r.keypoints is None:
        return out
    confs = r.boxes.conf.cpu().numpy()
    xyxy = r.boxes.xyxy.cpu().numpy()
    kxy = r.keypoints.xy.cpu().numpy()
    kc = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
    for i, c in enumerate(confs):
        if c < PERSON_CONF:
            continue
        x1, y1, x2, y2 = xyxy[i]
        k, kcf = kxy[i], kc[i]
        if (y2 - y1) > STAND_RATIO * (x2 - x1) and max(kcf[L_ANK], kcf[R_ANK]) >= KP_CONF:
            continue  # 키가 길고 발목까지 보이면 서 있는 사람(감독관 등)
        # 자리 배정 기준점: 어깨 중간점 (안 보이면 박스 위쪽 1/3 지점)
        if kcf[L_SH] >= KP_CONF and kcf[R_SH] >= KP_CONF:
            anchor = ((k[L_SH][0] + k[R_SH][0]) / 2, (k[L_SH][1] + k[R_SH][1]) / 2)
        else:
            anchor = ((x1 + x2) / 2, y1 + (y2 - y1) / 3)
        out.append({"box": (x1, y1, x2, y2), "area": (x2 - x1) * (y2 - y1),
                    "kxy": k, "kc": kcf, "anchor": anchor})
    return out


def assign(people, seats):
    """자리 영역 안에 기준점이 있는 사람을 그 자리에 배정 (자리당 1명, 큰 사람 우선)"""
    taken, result = set(), {}
    for s in seats:
        cands = [(p["area"], i) for i, p in enumerate(people)
                 if i not in taken and inside(p["anchor"], s["zone"])]
        if cands:
            _, i = max(cands)
            taken.add(i)
            result[s["id"]] = people[i]
    return result
