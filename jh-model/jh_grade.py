"""
자동 채점기: 정답표(실제로 한 행동)와 감독 결과(events_*.csv)를 시간으로 겹쳐 보고
항목별로 맞음 / 놓침 / 오탐을 셉니다.

정답표 (csv, utf-8)
    seat_id,event,start,end,memo
    ME,옷 만지기,00:20,00:25,옷깃 5초
    ME,자리비움,01:00,01:40,화장실
  - seat_id : 좌석 ID (S1, S2 ...). ME 라고 쓰면 --me 로 준 좌석 (안 주면 사건이 가장 많은 좌석)
  - event   : 자리비움 / 손목 책상 밖 / 옷 만지기   (옷 만지기 한 줄 = 손을 댔다 뗀 한 번)
  - start, end : 녹화 경과 시간 mm:ss

판정 (같은 좌석, 같은 행동끼리)
  - 맞음 : 정답 구간과 감지 구간이 겹침 (앞뒤 TOL 초 여유)
  - 놓침 : 정답 구간인데 겹치는 감지가 없음
  - 오탐 : 감지됐는데 겹치는 정답이 없음
  - 옷 만지기는 두 방식 모두 채점: 덩어리(TOUCH_SEC 이상, 괄호 밖) / 동작(댔다 뗌, 괄호 안)

실행 예
    python jh_grade.py jh_test_results/jh_answer_02.csv                 # 가장 최근 결과와 비교
    python jh_grade.py jh_test_results/jh_answer_02.csv 20261210_152344 --me S5
    python jh_grade.py 정답.csv --offset 5   # 순서표보다 5초 늦게 시작했으면 정답 시간을 5초 뒤로
"""

import argparse
import csv
import glob
import os

TOL = 2.0  # 임의값. 정답과 감지 시간이 이 정도 어긋나도 맞음으로 봄

# 정답표 행동 → 채점할 감지 이름들 (화면 이름)
TARGETS = {
    "자리비움": [("자리비움", "AWAY")],
    "손목 책상 밖": [("손목 책상 밖", "HANDS OFF")],
    "옷 만지기": [("옷 만지기", "TOUCH 덩어리"), ("옷 만지기 동작", "TOUCH 동작(괄호)")],
}


def sec(mmss):
    m, s = mmss.strip().split(":")
    return int(m) * 60 + float(s)


def overlap(a, b, tol):
    return a[0] <= b[1] + tol and a[1] >= b[0] - tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("answer", help="정답표 csv")
    ap.add_argument("stamp", nargs="?", default="", help="결과 파일 이름의 시간 부분 (비우면 가장 최근)")
    ap.add_argument("--dir", default="results")
    ap.add_argument("--me", default="", help="정답표의 ME 를 이 좌석으로 (예: S5)")
    ap.add_argument("--offset", type=float, default=0.0, help="정답 시간에 더할 초 (늦게 시작했으면 +)")
    ap.add_argument("--tol", type=float, default=TOL)
    args = ap.parse_args()

    if args.stamp:
        stamp = args.stamp
    else:
        files = sorted(glob.glob(os.path.join(args.dir, "events_*.csv")), key=os.path.getmtime)
        if not files:
            raise SystemExit("results/ 에 결과가 없어요.")
        stamp = os.path.basename(files[-1])[len("events_"):-len(".csv")]
    with open(os.path.join(args.dir, f"events_{stamp}.csv"), encoding="utf-8-sig") as f:
        det = [r for r in csv.DictReader(f)]
    with open(args.answer, encoding="utf-8-sig") as f:
        ans = [r for r in csv.DictReader(f) if r.get("seat_id", "").strip()]

    me = args.me
    if not me:
        cnt = {}
        for r in det:
            if r["event"] != "자리비움":
                cnt[r["seat_id"]] = cnt.get(r["seat_id"], 0) + 1
        me = max(cnt, key=cnt.get) if cnt else "S1"

    truth = []
    for r in ans:
        sid = me if r["seat_id"].strip().upper() == "ME" else r["seat_id"].strip()
        truth.append({"seat": sid, "event": r["event"].strip(), "memo": r.get("memo", "").strip(),
                      "iv": (sec(r["start"]) + args.offset, sec(r["end"]) + args.offset),
                      "txt": f"{r['start']}~{r['end']}"})
    seats = sorted({t["seat"] for t in truth})

    lines = [f"# 채점 결과  events_{stamp}.csv  vs  {os.path.basename(args.answer)}",
             f"- 내 좌석(ME) = {me}, 시간 여유 ±{args.tol:g}초, 정답 시간 보정 {args.offset:+g}초", ""]
    lines += ["| 좌석 | 항목 | 정답 | 감지 | 맞음 | 놓침 | 오탐 | 맞힌 비율 |", "|---|---|---|---|---|---|---|---|"]
    detail = []
    for sid in seats:
        for ev, kinds in TARGETS.items():
            tr = [t for t in truth if t["seat"] == sid and t["event"] == ev]
            for kind, label in kinds:
                dd = [(sec(r["start"]), sec(r["end"]), r["start"], r["end"]) for r in det
                      if r["seat_id"] == sid and r["event"] == kind]
                if not tr and not dd:
                    continue
                hit = [t for t in tr if any(overlap(t["iv"], d[:2], args.tol) for d in dd)]
                miss = [t for t in tr if t not in hit]
                fp = [d for d in dd if not any(overlap(t["iv"], d[:2], args.tol) for t in tr)]
                rate = f"{100 * len(hit) / len(tr):.0f}%" if tr else "-"
                lines.append(f"| {sid} | {label} | {len(tr)} | {len(dd)} | {len(hit)} | {len(miss)} | {len(fp)} | {rate} |")
                for t in miss:
                    detail.append(f"- {sid} {label} **놓침** {t['txt']} {t['memo']}")
                for d in fp:
                    detail.append(f"- {sid} {label} **오탐** {d[2]}~{d[3]}")
    lines += ["", "- 정답: 실제로 한 횟수 / 감지: 결과 파일의 횟수",
              "- 덩어리는 이어진 동작을 하나로 합치므로 정답보다 적게 나오는 게 정상일 수 있음", ""]
    if detail:
        lines += ["## 놓침 · 오탐 구간 (녹화와 맞춰 보기)"] + detail
    else:
        lines += ["놓침 · 오탐 없음"]

    out = os.path.join(args.dir, f"grade_{stamp}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
