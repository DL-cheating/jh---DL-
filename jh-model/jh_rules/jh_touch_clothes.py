"""3) 옷(얼굴 밑) 만지기 → 백엔드 출력 횟수

방법: YOLO pose (→ 이미지)
  손목이 '양 어깨 사이 & 턱~가슴 높이' 영역 안에 TOUCH_SEC 이상 있으면 1회.
  (→ 이미지) 단계: 규칙만으로 턱 괴기·펜 물기와 헷갈리면
  상반신을 잘라 이미지 분류 모델로 다시 확인 (아직 안 만듦, 데이터 필요)
"""

from .jh_common import KP_CONF, L_SH, L_WR, NOSE, R_SH, R_WR, inside

NAME = "옷 만지기"
TOUCH_SEC = 1.0   # 임의값 (12/10 준혁: 2초 → 1.5초 → 1초, 감지를 잘 못해서)

# 반복 동작 세기 (임의값, 팀이 세는 기준을 정하면 조정)
#   touch_count : TOUCH_SEC 이상 이어진 덩어리 수 (오래 만짐 위주)
#   touch_moves : 손을 댔다 뗀 동작 수 (반복 위주) → 0.1초 이상 대면 1회, 0.5초 이상 떼야 다음 회
MOVE_NAME = "옷 만지기 동작"
MOVE_PRESS_SEC = 0.1   # 임의값 (12/10 준혁: 0.3 → 0.1초, 살짝 닿는 것도 셈)
MOVE_RELEASE_SEC = 0.5
SIDE = 0.2    # 영역을 어깨 너비의 이 비율만큼 좌우로 넓힘 (12/10 녹화본으로 조정: 0.1 → 0.2)
CHIN = 0.5    # 코~어깨 사이 이 비율 지점을 '턱'으로 봄
CHEST = 0.8   # 어깨선에서 어깨 너비의 이 비율만큼 아래까지 (12/10 녹화본으로 조정: 0.7 → 0.8)
DESK_MARGIN = 10  # 단, 책상 윗면보다 이만큼(px) 위까지만 → 책상 위에서 필기하는 손은 제외
WR_CONF = 0.4     # 옷을 쥐면 손목이 가려져 신뢰도가 떨어져서, 이 규칙만 기준을 낮춤 (0.5 → 0.4)


def zone(person, seat=None):
    """턱~가슴(배) 영역 (x1, y1, x2, y2). 코·양 어깨가 안 보이면 None"""
    k, kc = person["kxy"], person["kc"]
    if min(kc[NOSE], kc[L_SH], kc[R_SH]) < KP_CONF:
        return None
    sx1, sx2 = sorted([k[L_SH][0], k[R_SH][0]])
    sw = sx2 - sx1
    sh_y = (k[L_SH][1] + k[R_SH][1]) / 2
    nose_y = k[NOSE][1]
    bottom = sh_y + CHEST * sw
    if seat is not None:
        bottom = min(bottom, seat["desk"][1] - DESK_MARGIN)
    return (sx1 - SIDE * sw, nose_y + CHIN * (sh_y - nose_y), sx2 + SIDE * sw, bottom)


def judge(person, seat):
    if person is None:
        return False
    z = zone(person, seat)
    if z is None:
        return False
    k, kc = person["kxy"], person["kc"]
    return any(kc[j] >= WR_CONF and inside(k[j], z) for j in (L_WR, R_WR))
