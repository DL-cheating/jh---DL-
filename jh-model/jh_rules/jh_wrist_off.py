"""2) 손목 책상 위에 없음 → 백엔드 출력 횟수, 가중치 x 2 (사전경고 했음)

방법: YOLO pose
  양 손목이 모두 '책상 영역 아래'이거나 '가려져 안 보임'인 상태가
  WRIST_SEC 이상 이어지면 1회.
"""

from .jh_common import KP_CONF, L_WR, R_WR

NAME = "손목 책상 밖"
WRIST_SEC = 2.0


def judge(person, seat):
    if person is None:
        return False
    k, kc = person["kxy"], person["kc"]
    desk_bottom = seat["desk"][3]

    def off(j):
        return kc[j] < KP_CONF or k[j][1] > desk_bottom

    return off(L_WR) and off(R_WR)
