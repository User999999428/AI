"""평가 실험 결과 분석: 시간표(정답) vs 프로그램 판단(5단계 상태).

main.py --experiment 로 실험하면 sessions/ CSV에 1초마다
'프로그램 판단(state)'과 '시간표상 활동(exp_activity)'이 함께 기록된다. 이 둘을 비교한다.

[실행] 프로젝트 폴더(AI)에서 가상환경을 켠 뒤:
    python tools/eval_experiment.py              ← 가장 최근 실험
    python tools/eval_experiment.py --all        ← 지금까지 한 실험 모두 합쳐서
    python tools/eval_experiment.py --file sessions/session_....csv

[평가 방법]
    - 각 활동의 처음 6초는 '전환 구간'이라 정확도에서 뺀다.
      (프로그램은 일부러 늦게 반응한다: 졸음 1.5초, 딴 곳 2초, 자리 이탈 5초. 그리고 사람도 자세를 바꾸는 중)
    - 대신 '반응 시간'(활동을 바꾼 뒤 처음으로 맞는 판단이 나오기까지 걸린 시간)을 따로 잰다.

[결과]
    docs/presentation/generated/experiment_results.md
    docs/presentation/generated/figures/fig9_experiment_timeline.png, fig10_experiment_confusion.png
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "tools"))

from eda_report import FIG_DIR, OUT_DIR, md_table, setup_font  # noqa: E402
from focuseye import config  # noqa: E402
from focuseye.experiment import ACTIVITY_TRUTH  # noqa: E402

SESSION_DIR = PROJECT_DIR / config.SESSION_DIR
TRANSITION_S = 6.0  # 각 활동의 처음 6초는 정확도에서 뺀다 (자리 이탈 판단 5초 + 여유 1초)
TRUTH_ORDER = ["FOCUSED", "READING", "DISTRACTED", "DROWSY", "AWAY"]
PRED_ORDER = TRUTH_ORDER + ["UNKNOWN"]
ACTIVITY_KO = {"screen": "화면 보기", "book": "책 보기", "phone": "휴대폰 보기", "eyes_closed": "눈 감기", "away": "자리 비우기"}
STATE_COLORS = {"FOCUSED": "#2e9e44", "READING": "#3b7dd8", "DISTRACTED": "#f39c12",
                "DROWSY": "#d62728", "AWAY": "#9e9e9e", "UNKNOWN": "#e0e0e0"}

# (정답, 잘못된 판단) → 가능한 원인 (지금까지 프로젝트에서 확인한 사실을 바탕으로)
CAUSES = {
    ("DISTRACTED", "READING"): "휴대폰을 아래쪽(책상·무릎)에서 보면 고개를 숙이게 되어, 고개 각도만으로는 책 읽기와 구분할 수 없다",
    ("DISTRACTED", "FOCUSED"): "휴대폰을 화면 앞 높이로 들면 시선이 화면 범위(좌우 ±20°, 위아래 ±15°) 안에 들어온다",
    ("READING", "DISTRACTED"): "고개를 20°보다 덜 숙이고 눈만 내려 책을 보면 '고개 숙임'이 아니라 '시선이 화면 아래(딴 곳)'로 판단된다",
    ("READING", "DROWSY"): "고개를 숙이면 눈꺼풀이 내려와 EAR이 작아진다 → 고개 숙임용 기준값이 너무 높거나 고개 숙임으로 인식되지 않았다",
    ("READING", "FOCUSED"): "책이 화면 가까이(높게) 있어 시선이 화면 범위 안이었다",
    ("DROWSY", "READING"): "고개를 숙인 채 눈을 감으면 기준이 0.10으로 엄격해지는데, 내 웹캠의 감은 눈 EAR(약 0.11)이 그보다 크다",
    ("DROWSY", "FOCUSED"): "감은 눈의 EAR이 기준값보다 커서 '감음'으로 잡지 못했다 (c 키 보정 값 확인 필요)",
    ("DROWSY", "DISTRACTED"): "눈을 감으면 고개 각도만으로 시선을 판단하는데, 고개가 화면 밖을 향해 있었다",
    ("AWAY", "UNKNOWN"): "자리를 떠난 뒤 5초(AWAY_SECONDS)가 지나기 전에는 '판단 보류'로 둔다 (전환 구간 6초 뒤에도 남았다면 얼굴이 늦게 사라졌을 수 있음)",
    ("FOCUSED", "DISTRACTED"): "화면 가장자리를 볼 때 시선이 범위를 벗어났거나, 보정한 '정면'이 실제 화면 가운데와 달랐다",
    ("FOCUSED", "READING"): "화면을 볼 때도 고개가 20° 넘게 숙여진 것으로 계산됐다 (c 키 보정을 안 했거나 카메라가 높이 있음)",
    ("FOCUSED", "DROWSY"): "눈을 가늘게 뜨거나 웃어서 EAR이 기준보다 작아졌다",
}


def cause(truth, pred):
    if pred == "UNKNOWN":
        return CAUSES.get((truth, pred), "얼굴을 잠깐 못 찾았다 (손으로 가림, 조명, 고개를 많이 돌림 등)")
    if truth == "AWAY":
        return "자리를 비웠는데 얼굴을 찾았다 (뒤에 다른 사람이나 사진이 보였을 수 있음)"
    return CAUSES.get((truth, pred), "(원인을 직접 확인해 보세요)")


def load(args):
    if args.file:
        files = [Path(args.file)]
    else:
        files = []
        for f in sorted(SESSION_DIR.glob("session_*.csv")):
            d = pd.read_csv(f, encoding="utf-8-sig", usecols=lambda c: c in ("exp_activity",))
            if "exp_activity" in d and d["exp_activity"].notna().any():
                files.append(f)
        if not args.all:
            files = files[-1:]
    parts = []
    for f in files:
        d = pd.read_csv(f, encoding="utf-8-sig")
        d = d[d["exp_activity"].notna()].copy()
        d["run"] = f.stem.replace("session_", "")
        parts.append(d)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="평가 실험: 시간표(정답) vs 프로그램 판단")
    parser.add_argument("--file", help="세션 CSV 파일 (없으면 가장 최근 실험)")
    parser.add_argument("--all", action="store_true", help="모든 실험을 합쳐서 평가")
    args = parser.parse_args()

    df = load(args)
    if df.empty:
        print("[오류] 실험 기록이 없습니다. 먼저 python main.py --experiment 로 실험하세요 (c 보정 → e 시작).")
        return 1

    df["truth"] = df["exp_activity"].map(ACTIVITY_TRUTH)
    df["pred"] = df["state"]
    # 활동을 시작한 뒤 지난 시간 (같은 실험·같은 순서의 활동 안에서)
    df["t_in"] = df["exp_t"] - df.groupby(["run", "exp_segment"])["exp_t"].transform("min")
    df["correct"] = df["truth"] == df["pred"]
    ev = df[df["t_in"] >= TRANSITION_S]  # 전환 구간을 뺀 평가용 데이터
    runs = df["run"].nunique()
    if ev.empty:
        print(f"[오류] 평가할 기록이 없습니다. 각 활동이 {TRANSITION_S:.0f}초보다 길어야 합니다 (처음 {TRANSITION_S:.0f}초는 전환 구간).")
        print("       실험을 끝까지 했는지, 너무 일찍 q를 누르지 않았는지 확인하세요.")
        return 1

    # 1) 활동별 정확도와 반응 시간
    rows, notes = [], []
    for act in ACTIVITY_TRUTH:
        part, allpart = ev[ev["exp_activity"] == act], df[df["exp_activity"] == act]
        if part.empty:
            continue
        truth = ACTIVITY_TRUTH[act]
        acc = part["correct"].mean()
        # 반응 시간: 활동마다 처음으로 맞는 판단이 나온 시각
        reacts = []
        for _, seg in allpart.groupby(["run", "exp_segment"]):
            hit = seg[seg["correct"]]
            reacts.append(hit["t_in"].min() if len(hit) else np.nan)
        reacts = pd.Series(reacts)
        wrong = part[~part["correct"]]["pred"].value_counts()
        top_wrong = f"{wrong.index[0]} {wrong.iloc[0] / len(part):.0%}" if len(wrong) else "-"
        rows.append({"활동": ACTIVITY_KO[act], "정답 상태": truth, "평가 개수(초)": len(part),
                     "정확도": f"{acc:.1%}", "가장 많이 틀린 판단": top_wrong,
                     "평균 반응 시간(초)": "반응 없음" if reacts.isna().all() else f"{reacts.mean():.1f}",
                     "반응 못 한 횟수": f"{int(reacts.isna().sum())}/{len(reacts)}"})
        parts = [f"**{ACTIVITY_KO[act]} → {truth}: 정확도 {acc:.1%}**."]
        if len(wrong):
            p = wrong.index[0]
            parts.append(f"틀린 경우는 주로 {p}({wrong.iloc[0] / len(part):.0%}). 가능한 원인: {cause(truth, p)}.")
        if not reacts.isna().all():
            parts.append(f"평균 반응 시간 {reacts.mean():.1f}초.")
        if reacts.isna().any():
            parts.append(f"{int(reacts.isna().sum())}번은 그 활동이 끝날 때까지 한 번도 맞게 판단하지 못했다.")
        notes.append(" ".join(parts))

    # 2) 혼동행렬 (전환 구간 제외)
    cm = pd.crosstab(pd.Categorical(ev["truth"], TRUTH_ORDER), pd.Categorical(ev["pred"], PRED_ORDER), dropna=False)
    cm.index.name, cm.columns.name = "정답 \\ 판단", None
    overall = ev["correct"].mean()
    present = [t for t in TRUTH_ORDER if (ev["truth"] == t).any()]
    balanced = np.mean([ev[ev["truth"] == t]["correct"].mean() for t in present])
    precision = []
    for s in PRED_ORDER:
        said = ev[ev["pred"] == s]
        if len(said) and s != "UNKNOWN":
            precision.append({"판단": s, "그렇게 판단한 수": len(said), "그중 맞은 비율 (정밀도)": f"{(said['truth'] == s).mean():.1%}"})

    # 3) 그래프
    plt, ko = setup_font()
    T = (lambda k, e: k) if ko else (lambda k, e: e)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    first = df[df["run"] == df["run"].iloc[-1]]  # 타임라인은 마지막 실험 하나
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(12, 4.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax0.plot(first["exp_t"] / 60, first["score"], color="black", linewidth=1.2)
    ax0.set_ylim(0, 105); ax0.set_ylabel(T("집중도", "Focus"))
    ax0.set_title(T("평가 실험: 시간표(정답)와 프로그램 판단", "Experiment: schedule (truth) vs program decision"))
    for _, r in first.iterrows():
        x = r["exp_t"] / 60
        ax1.axvspan(x, x + 1 / 60, ymin=0.52, ymax=1.0, color=STATE_COLORS[r["truth"]], linewidth=0)
        ax1.axvspan(x, x + 1 / 60, ymin=0.0, ymax=0.48, color=STATE_COLORS.get(r["pred"], "white"), linewidth=0)
    ax1.set_yticks([0.25, 0.75]); ax1.set_yticklabels([T("프로그램", "Program"), T("정답", "Truth")])
    ax1.set_xlabel(T("실험 시간 (분)", "Experiment time (min)"))
    from matplotlib.patches import Patch
    ax1.legend(handles=[Patch(color=c, label=s) for s, c in STATE_COLORS.items()], loc="upper center",
               bbox_to_anchor=(0.5, -0.45), ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig9_experiment_timeline.png", dpi=150); plt.close(fig)

    rate = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.imshow(rate.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(TRUTH_ORDER)):
        for j in range(len(PRED_ORDER)):
            v, n = rate.values[i, j], cm.values[i, j]
            if n:
                ax.text(j, i, f"{v:.0%}\n({n})", ha="center", va="center", fontsize=8, color="white" if v > 0.5 else "black")
    ax.set_xticks(range(len(PRED_ORDER))); ax.set_xticklabels(PRED_ORDER, fontsize=8, rotation=20)
    ax.set_yticks(range(len(TRUTH_ORDER))); ax.set_yticklabels(TRUTH_ORDER, fontsize=8)
    ax.set_xlabel(T("프로그램 판단", "Program decision")); ax.set_ylabel(T("정답 (시간표)", "Truth (schedule)"))
    ax.set_title(T(f"상태 판단 혼동행렬 (전환 {TRANSITION_S:.0f}초 제외, 행 = 100%)", f"Confusion matrix (first {TRANSITION_S:.0f}s excluded)"))
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig10_experiment_confusion.png", dpi=150); plt.close(fig)

    # 4) 문서
    stamp = f"> 자동 생성: {datetime.now():%Y-%m-%d %H:%M} · `python tools/eval_experiment.py{' --all' if args.all else ''}` · 실험 {runs}회\n"
    text = ["# 평가 실험 결과: 집중 상태 판단이 맞는가 (자동 생성)", "", stamp,
            f"- 평가한 시간: {len(ev)}초 (각 활동의 처음 {TRANSITION_S:.0f}초 전환 구간 제외, 전체 기록 {len(df)}초)",
            f"- **전체 정확도 {overall:.1%}**, 상태별 정확도의 평균(균형 정확도) {balanced:.1%}", "",
            "## 활동별 정확도와 반응 시간", "", md_table(pd.DataFrame(rows)), "",
            "반응 시간 = 활동을 바꾼 뒤 처음으로 맞는 판단이 나오기까지 걸린 시간 (설계상 졸음 1.5초, 딴 곳 2초, 자리 이탈 5초가 걸림)", "",
            "## 혼동행렬 (전환 구간 제외, 단위: 초)", "", md_table(cm.reset_index()), "",
            "![혼동행렬](figures/fig10_experiment_confusion.png)", "",
            "## 판단별 정밀도 (그렇게 판단했을 때 맞을 확률)", "", md_table(pd.DataFrame(precision)), "",
            "## 시간에 따른 비교", "", "![타임라인](figures/fig9_experiment_timeline.png)", "",
            "위 띠 = 정답(시간표), 아래 띠 = 프로그램 판단. 색이 같으면 맞힌 것.", "",
            "## 분석 (자동 생성 초안 - 실험할 때 실제로 어땠는지 떠올리며 확인하세요)", ""]
    text += [f"{i}. {n}" for i, n in enumerate(notes, 1)]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "experiment_results.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    print(f"[실험 {runs}회] 평가 {len(ev)}초, 전체 정확도 {overall:.1%}, 균형 정확도 {balanced:.1%}")
    print(md_table(pd.DataFrame(rows)))
    print("\n[분석]")
    for n in notes:
        print(" - " + n.replace("**", ""))
    print(f"\n[저장] {OUT_DIR.relative_to(PROJECT_DIR)}/experiment_results.md, figures/fig9, fig10")
    return 0


if __name__ == "__main__":
    sys.exit(main())
