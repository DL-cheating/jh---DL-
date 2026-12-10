"""3) 옷(얼굴 밑) 만지기 → 백엔드 출력 횟수

방법: YOLO pose (→ 이미지)
  손목이 '양 어깨 사이 & 턱~가슴 높이' 영역 안에 TOUCH_SEC 이상 있으면 1회.
  (→ 이미지) 단계: 규칙만으로 턱 괴기·펜 물기와 헷갈리면
  상반신을 잘라 이미지 분류 모델로 다시 확인 (아직 안 만듦, 데이터 필요)
"""

from .jh_common import KP_CONF, L_SH, L_WR, NOSE, R_SH, R_WR, inside

NAME = "옷 만지기"
TOUCH_SEC = 2.0
SIDE = 0.1    # 영역을 어깨 너비의 이 비율만큼 좌우로 넓힘
CHIN = 0.5    # 코~어깨 사이 이 비율 지점을 '턱'으로 봄
CHEST = 0.7   # 어깨선에서 어깨 너비의 이 비율만큼 아래를 '가슴'으로 봄


def zone(person):
    """턱~가슴 영역 (x1, y1, x2, y2). 코·양 어깨가 안 보이면 None"""
    k, kc = person["kxy"], person["kc"]
    if min(kc[NOSE], kc[L_SH], kc[R_SH]) < KP_CONF:
        return None
    sx1, sx2 = sorted([k[L_SH][0], k[R_SH][0]])
    sw = sx2 - sx1
    sh_y = (k[L_SH][1] + k[R_SH][1]) / 2
    nose_y = k[NOSE][1]
    return (sx1 - SIDE * sw, nose_y + CHIN * (sh_y - nose_y), sx2 + SIDE * sw, sh_y + CHEST * sw)


def judge(person, seat):
    if person is None:
        return False
    z = zone(person)
    if z is None:
        return False
    k, kc = person["kxy"], person["kc"]
    return any(kc[j] >= KP_CONF and inside(k[j], z) for j in (L_WR, R_WR))
