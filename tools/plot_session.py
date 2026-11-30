"""세션 기록(CSV)으로 집중도 그래프 그리기 (6단계).

프로그램을 끈 뒤, sessions/ 폴더의 기록으로 '이번 공부 시간 전체'의 집중도 그래프를 그린다.
웹캠·사진은 전혀 쓰지 않는다. 숫자 기록만 읽는다.

[사용법] 프로젝트 폴더(AI)에서 가상환경을 켠 뒤:
    python tools/plot_session.py                  ← 가장 최근 세션 그래프 창 띄우기
    python tools/plot_session.py --list           ← 세션 목록 보기
    python tools/plot_session.py --file sessions/session_2026-11-30_14-30-05.csv
    python tools/plot_session.py --save           ← 그래프 그림 파일로도 저장 (보고서용)

[그래프 읽는 법]
    위: 집중도 꺾은선 (초록 점선 70 = GOOD, 빨간 점선 40 = LOW)
    아래: 시간대별 상태 띠 (초록 집중, 파랑 책, 주황 딴 곳, 빨강 졸음, 회색 자리 비움)
"""

import argparse
import csv
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from focuseye import config  # noqa: E402

SESSION_DIR = PROJECT_DIR / config.SESSION_DIR

# 상태별 색 (그래프 아래 띠)
STATE_COLORS = {
    "FOCUSED": "#2e9e44",     # 초록
    "READING": "#3b7dd8",     # 파랑
    "DISTRACTED": "#f39c12",  # 주황
    "DROWSY": "#d62728",      # 빨강
    "AWAY": "#9e9e9e",        # 회색
    "UNKNOWN": "#e0e0e0",     # 연한 회색
}


def session_files():
    return sorted(SESSION_DIR.glob("session_*.csv"))


def read_session(path):
    """CSV를 읽어 (경과 분, 점수, 상태) 목록으로 돌려준다."""
    rows = []
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            score = float(r["score"]) if r["score"] else None
            rows.append((float(r["elapsed_s"]) / 60, score, r["state"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description="세션 기록으로 집중도 그래프 그리기")
    parser.add_argument("--file", type=Path, help="세션 CSV 파일 (없으면 가장 최근)")
    parser.add_argument("--list", action="store_true", help="세션 목록만 보기")
    parser.add_argument("--save", action="store_true", help="그래프를 그림 파일(PNG)로도 저장")
    parser.add_argument("--no-show", action="store_true", help="창을 띄우지 않기 (--save와 함께)")
    args = parser.parse_args()

    files = session_files()
    if args.list:
        if not files:
            print("세션 기록이 없습니다.")
        for f in files:
            print(f"  {f.relative_to(PROJECT_DIR)}")
        return 0

    path = args.file or (files[-1] if files else None)
    if path is None or not Path(path).exists():
        print(f"[오류] 세션 기록이 없습니다. 먼저 python main.py 로 공부 기록을 만드세요. ({SESSION_DIR})")
        return 1

    rows = read_session(path)
    if len(rows) < 2:
        print("[오류] 기록이 너무 짧습니다 (2초 이상 필요).")
        return 1

    import matplotlib  # 그래프 라이브러리 (mediapipe와 함께 설치됨)
    if args.no_show:
        matplotlib.use("Agg")  # 창 없이 그림만 만들기
    import matplotlib.pyplot as plt

    minutes = [m for m, _, _ in rows]
    fig, (ax, band) = plt.subplots(2, 1, figsize=(10, 5), sharex=True,
                                   gridspec_kw={"height_ratios": [4, 1]})

    # 1) 집중도 꺾은선 (점수가 없는 구간은 끊어서 그림)
    ax.plot(minutes, [s if s is not None else float("nan") for _, s, _ in rows], color="black", linewidth=1.5)
    ax.axhline(config.SCORE_GOOD, color="green", linestyle="--", linewidth=1, label=f"GOOD ({config.SCORE_GOOD})")
    ax.axhline(config.SCORE_LOW, color="red", linestyle="--", linewidth=1, label=f"LOW ({config.SCORE_LOW})")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Focus score")
    ax.set_title(f"FocusEye+ session: {Path(path).stem.replace('session_', '')}")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)

    # 2) 상태 띠: 한 줄(1초)마다 그 상태 색으로 칠한다
    for i in range(len(rows) - 1):
        band.axvspan(rows[i][0], rows[i + 1][0], color=STATE_COLORS.get(rows[i][2], "white"), linewidth=0)
    band.set_yticks([])
    band.set_xlabel("Minutes")
    band.set_xlim(minutes[0], minutes[-1])
    # 범례: 실제로 나온 상태만
    from matplotlib.patches import Patch
    used = [s for s in STATE_COLORS if any(r[2] == s for r in rows)]
    band.legend(handles=[Patch(color=STATE_COLORS[s], label=s) for s in used],
                loc="upper center", bbox_to_anchor=(0.5, -0.9), ncol=len(used), fontsize=8, frameon=False)
    fig.tight_layout()

    if args.save:
        # 숫자로 그린 그래프 그림만 저장한다 (얼굴 사진이 아님)
        out = Path(path).with_suffix(".png")
        fig.savefig(out, dpi=150)
        print(f"[저장] {out.relative_to(PROJECT_DIR)}")
    if not args.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
