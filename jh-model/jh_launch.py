"""
바탕화면 실행 파일(시험감독 실행/*.bat)이 부르는 실행기

    python jh_launch.py me        각도 맞추고 녹화 (나만 판정, 모자이크 없음)
    python jh_launch.py quick     지난 자리 그대로 바로 녹화 (나만)
    python jh_launch.py multi     보이는 사람마다 자리 만들고 모두 판정
    python jh_launch.py result    가장 최근 결과 창 + 결과 폴더
    python jh_launch.py trim      가장 최근 녹화에서 앞부분 빼고 결과 보기
    python jh_launch.py latest    가장 최근 녹화본 + 결과 창
    python jh_launch.py pick      녹화본 골라서 영상 + 결과 창
"""

import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
PY = [sys.executable, "-P", "-W", "ignore"]
ENV = {**os.environ, "PYTHONPATH": HERE, "PYTHONIOENCODING": "utf-8"}
END = "끝낼 때: 감독 창을 누르고 q  (안 되면 Esc 또는 창 X)"


def run(*args):
    return subprocess.call(PY + list(args), env=ENV)


def banner(*lines):
    print("=" * 50)
    for ln in lines:
        print(" " + ln)
    print("=" * 50)


def seats_then_monitor(setup_args, monitor_args):
    if os.path.exists("seating.csv"):
        os.remove("seating.csv")
    if run("jh_seat_setup.py", *setup_args) != 0:
        return
    run("jh_exam_monitor.py", *monitor_args)
    print("\n결과와 녹화는 jh-model\\results 폴더에 있어요.")


def videos():
    return sorted(glob.glob(os.path.join("results", "video_*.mp4")), key=os.path.getmtime)


def open_video_and_result(v):
    stamp = os.path.basename(v)[len("video_"):-len(".mp4")]
    print(f"녹화: {os.path.basename(v)}")
    os.startfile(os.path.abspath(v))
    if os.path.exists(os.path.join("results", f"summary_{stamp}.json")):
        print("결과 창은 아무 키나 누르거나 X 로 닫으세요.")
        run("jh_show_result.py", stamp)
    else:
        print("이 녹화의 결과 파일이 없어요.")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "me":
        banner("1) angle 창: 각도 맞추고 Enter", "2) 감독 화면: 녹화 시작 (나만 판정, 모자이크 없음)", "3) " + END)
        seats_then_monitor(["--empty", "4", "--live", "--no-blur"], ["--only-me"])
    elif mode == "quick":
        banner("지난번에 맞춘 자리 그대로 바로 녹화 (나만 판정, 모자이크 없음)",
               "노트북이나 의자를 옮겼으면 1번 파일을 쓰세요.", END)
        run("jh_exam_monitor.py", "--only-me")
        print("\n결과와 녹화는 jh-model\\results 폴더에 있어요.")
    elif mode == "multi":
        banner("화면에 앉아 있는 사람마다 자리를 자동으로 만들고 모두 판정 (모자이크 없음)",
               "1) angle 창: 모두 보이게 각도 맞추고 Enter", "2) 감독 화면: 녹화 시작", "3) " + END)
        seats_then_monitor(["--auto", "--live", "--no-blur"], [])
    elif mode == "result":
        print("가장 최근 결과 창을 띄워요. (아무 키나 누르거나 X 로 닫기)")
        run("jh_show_result.py")
        os.startfile(os.path.abspath("results"))
    elif mode == "trim":
        print("가장 최근 녹화에서, 시험을 시작한 녹화 시간을 넣으면 그 전 부분을 빼고 다시 셉니다.")
        sec = input("몇 초부터 시작했나요? (예: 10 또는 1:05) : ").strip()
        files = [f for f in glob.glob(os.path.join("results", "summary_*.json")) if "_from" not in f]
        if not files:
            print("결과가 없어요.")
            return
        stamp = os.path.basename(max(files, key=os.path.getmtime))[len("summary_"):-len(".json")]
        if run("jh_trim.py", stamp, "--from", sec) == 0:
            n = int(float(sec.split(":")[0]) * 60 + float(sec.split(":")[1])) if ":" in sec else int(float(sec))
            run("jh_show_result.py", f"{stamp}_from{n}")
    elif mode == "latest":
        vs = videos()
        if not vs:
            print("녹화본이 없어요.")
            return
        open_video_and_result(vs[-1])
    elif mode == "pick":
        vs = videos()
        if not vs:
            print("녹화본이 없어요.")
            return
        print("녹화본 목록 (맨 아래가 가장 최근)")
        for i, v in enumerate(vs, 1):
            print(f"  {i:>2}) {os.path.basename(v)}")
        pick = input("볼 번호를 입력하세요 : ").strip()
        if not pick.isdigit() or not 1 <= int(pick) <= len(vs):
            print("번호가 없어요.")
            return
        open_video_and_result(vs[int(pick) - 1])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
