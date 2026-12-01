"""눈 뜸/감음 분류 모델 학습·비교 (모델 선정 → 구현 → 성능 평가).

tools/eda_report.py가 만든 '전처리 끝난 숫자 데이터'로 세 모델을 비교한다.
    ① 기준값 규칙   : EAR < 0.18 이면 눈 감음 (지금 프로그램의 기본 방식, 학습 없음)
    ② 로지스틱 회귀 : 여러 숫자에 가중치를 곱해 더한 값으로 '감음일 확률'을 계산
    ③ 결정 트리     : "EAR이 0.15보다 작은가?" 같은 질문을 차례로 던져 분류 (깊이 3)
    (참고) 현재 프로그램 규칙: 고개를 20° 넘게 숙이면 기준값 0.10, 아니면 0.18

[실행] 프로젝트 폴더(AI)에서 가상환경을 켠 뒤 (먼저 python tools/eda_report.py 실행):
    python tools/train_models.py

[결과]
    docs/presentation/generated/model_results.md   성능 표, 혼동행렬, 상황별 정확도, 틀린 사례 분석, 결론
    docs/presentation/generated/figures/fig5~8      혼동행렬, 모델 비교, 결정 트리, 상황별 정확도 그래프
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "tools"))

from eda_report import FIG_DIR, LABEL_KO, OUT_DIR, PROCESSED_DIR, md_table, setup_font  # noqa: E402
from focuseye import config  # noqa: E402

SEED = 42  # 무작위로 나눌 때 매번 같은 결과가 나오도록 고정
TEST_RATIO = 0.3  # 테스트 데이터 비율
FEATURES = ["ear_left", "ear_right", "head_pitch", "head_yaw"]  # 모델 입력 (독립변수)
TH = config.EAR_THRESHOLD  # 0.18
HEAD_DOWN_DEG = config.HEAD_DOWN_DEG  # 20
TH_DOWN = config.HEAD_DOWN_EAR_THRESHOLD  # 0.10

# 정답 만들기: 눈 감음 = 1 (찾아야 할 대상), 눈 뜸 = 0
CLOSED_LABELS = {"closed", "head_down_closed"}
SITUATION_KO = {**LABEL_KO, "cew_open": "CEW 눈 뜸", "cew_closed": "CEW 눈 감음"}

# 결론을 정하는 기준 (결과를 보기 전에 미리 정해 둔다)
MIN_F1_GAIN = 0.03  # 머신러닝 모델이 규칙보다 F1이 이만큼 이상 좋아야 바꿀 가치가 있다
TREE_TOLERANCE = 0.01  # 결정 트리가 로지스틱보다 이 정도까지만 낮으면, 설명하기 쉬운 트리를 고른다


# ── 1. 데이터 준비 ──────────────────────────────────────────

def load(include_highres=False):
    parts = []
    photo = PROCESSED_DIR / "photo_clean.csv"
    if photo.exists():
        d = pd.read_csv(photo, encoding="utf-8-sig")
        # CEW 100×100과 고해상도는 같은 사진의 두 버전일 가능성이 높다 (눈 감음이 둘 다 1192장).
        # 둘 다 넣으면 같은 사진이 훈련과 테스트에 나뉘어 들어가(데이터 누수) 점수가 부풀려질 수 있고,
        # 눈 감음만 두 번 들어가 감음:뜸 비율도 치우친다. 그래서 둘 다 있으면 100×100만 쓴다.
        names = set(d["dataset"])
        if {"cew_100", "cew_highres"} <= names and not include_highres:
            print("[안내] CEW 100×100과 고해상도가 같은 사진일 수 있어, 모델 학습·평가에는 100×100만 씁니다."
                  " (둘 다 쓰려면 --include-highres)")
            d = d[d["dataset"] != "cew_highres"].reset_index(drop=True)
        d["situation"] = "cew_" + d["label"]  # 상황 이름 (틀린 사례 분석용)
        d["group"] = d["dataset"] + ":" + d.index.astype(str)  # 사진은 한 장이 한 묶음
        parts.append(d)
    cam = PROCESSED_DIR / "webcam_clean.csv"
    if cam.exists():
        d = pd.read_csv(cam, encoding="utf-8-sig")
        d["situation"] = d["label"]
        d["group"] = d["session"] + ":" + d["take"].astype(str)  # 웹캠은 10초 기록 한 번이 한 묶음
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["closed"] = df["label"].isin(CLOSED_LABELS).astype(int)  # 정답
    return df.dropna(subset=FEATURES + ["ear"])


def split(df):
    """훈련/테스트 나누기.

    웹캠은 '10초 기록 한 번(take)' 단위로 나눈다. 연속된 프레임은 거의 똑같아서,
    프레임 단위로 무작위로 나누면 훈련과 거의 같은 프레임이 테스트에 들어가 점수가 부풀려진다(데이터 누수).
    상황(눈 뜸, 책 읽기 ...)마다 약 30%의 묶음을 테스트로 보내, 모든 상황이 테스트에 들어가게 한다.
    """
    rng = np.random.default_rng(SEED)
    test_groups, warnings = set(), []
    for (ds, sit), part in df.groupby(["dataset", "situation"]):
        groups = sorted(part["group"].unique())
        rng.shuffle(groups)
        if len(groups) < 2:
            warnings.append(f"{ds} {sit}: 묶음이 {len(groups)}개뿐이라 모두 훈련에 씀 (테스트에 없음)")
            continue
        n_test = max(1, round(len(groups) * TEST_RATIO))
        test_groups.update(groups[:n_test])
    is_test = df["group"].isin(test_groups)
    return df[~is_test].copy(), df[is_test].copy(), warnings


# ── 2. 모델 ─────────────────────────────────────────────────

def rule_predict(d):
    """① 기준값 규칙: 두 눈 평균 EAR < 0.18 이면 감음."""
    return (d["ear"] < TH).astype(int).to_numpy()


def program_rule_predict(d):
    """(참고) 현재 프로그램 규칙: 고개를 숙이면(pitch < -20°) 기준 0.10, 아니면 0.18.

    주의: 프로그램은 c 키 보정 후 각도를 쓰지만, 여기 데이터는 보정 전 각도다.
    """
    th = np.where(d["head_pitch"] < -HEAD_DOWN_DEG, min(TH, TH_DOWN), TH)
    return (d["ear"] < th).astype(int).to_numpy()


def train(train_df):
    X, y = train_df[FEATURES], train_df["closed"]
    # 로지스틱 회귀: 숫자 크기를 맞춰(표준화) 넣는다. 각도(수십)와 EAR(0.0x)의 단위가 너무 달라서
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)
    # 결정 트리: 깊이 3까지만 → 사람이 읽을 수 있는 규칙이 되고, 훈련 데이터만 외우는 것(과적합)도 줄인다
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=SEED).fit(X, y)
    return logistic, tree


def metrics(y, pred):
    return {"정확도": accuracy_score(y, pred), "정밀도": precision_score(y, pred, zero_division=0),
            "재현율": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0)}


# ── 3. 결과 정리 ─────────────────────────────────────────────

def analyze_errors(test, preds):
    """틀린 사례를 상황별로 분석해 문장으로 만든다 (숫자를 보고 자동으로)."""
    out = []
    for sit, part in test.groupby("situation"):
        name = SITUATION_KO.get(sit, sit)
        truth = "감음" if part["closed"].iloc[0] else "뜸"
        wrong = {m: (p[part.index] != part["closed"]).mean() for m, p in preds.items()}
        worst = max(wrong, key=wrong.get)
        if wrong[worst] == 0:
            continue
        line = f"**{name}** (정답: {truth}, 테스트 {len(part)}개): " + ", ".join(f"{m} {w:.1%}" for m, w in wrong.items()) + " 틀림."
        rule_wrong = part[preds["① 기준값 규칙"][part.index] != part["closed"]]
        if len(rule_wrong):
            line += (f" 기준값 규칙이 틀린 경우의 EAR 중앙값 {rule_wrong['ear'].median():.3f}"
                     f"{' (0.18보다 작아서 감음으로 오판)' if truth == '뜸' else ' (0.18 이상이라 뜸으로 오판)'},"
                     f" 고개 pitch 중앙값 {rule_wrong['head_pitch'].median():+.0f}°.")
        best = min(wrong, key=wrong.get)
        if wrong[best] < wrong["① 기준값 규칙"]:
            line += f" → 가장 적게 틀린 모델: {best} (기준값 규칙 {wrong['① 기준값 규칙']:.1%} → {wrong[best]:.1%})."
        out.append(line)
    return out


def why_better(tree, logistic, has_webcam):
    """모델이 어떤 입력을 중요하게 썼는지 (왜 규칙보다 나은지 설명용)."""
    imp = pd.Series(tree.feature_importances_, index=FEATURES).sort_values(ascending=False)
    coef = pd.Series(logistic[-1].coef_[0], index=FEATURES)
    lines = ["- 결정 트리가 판단에 쓴 입력의 중요도: " + ", ".join(f"`{f}` {v:.0%}" for f, v in imp.items() if v > 0) + "."]
    if imp.get("head_pitch", 0) > 0.05:
        lines.append("- 결정 트리는 EAR뿐 아니라 **고개 각도(head_pitch)도 사용**한다. "
                     "EAR만 쓰는 규칙은 '고개를 숙여 눈이 가늘어 보이는 것'과 '눈을 감은 것'을 구분할 수 없지만, "
                     "고개 각도를 함께 보면 구분할 수 있다.")
    else:
        lines.append("- 결정 트리는 고개 각도를 거의 쓰지 않았다 → 이 데이터에서는 EAR만으로도 대부분 구분된다."
                     + ("" if has_webcam else
                        " 단, 사진 데이터에는 고개를 숙인 사진이 거의 없어서 고개 각도가 쓸모 있는 상황(책 읽기 등)을 배울 기회가 없었다."))
    lines.append(f"- 로지스틱 회귀 가중치(표준화 후): " + ", ".join(f"`{f}` {v:+.2f}" for f, v in coef.items()) +
                 ". EAR 가중치가 음수면 'EAR이 작을수록 감음'이라는 뜻이다.")
    if abs(coef["head_pitch"]) > 0.2:  # 고개 각도를 의미 있게 쓴 경우만 설명
        if coef["head_pitch"] > 0:
            lines.append("- `head_pitch` 가중치가 +이므로, 고개를 숙일수록(pitch가 작을수록) '뜸' 쪽으로 판단한다. "
                         "→ 고개를 숙이면 눈을 떠도 EAR이 작아지는 것을 모델이 스스로 보정한 것이다.")
        else:
            lines.append("- `head_pitch` 가중치가 -이므로, 고개를 숙일수록(pitch가 작을수록) '감음' 쪽으로 판단한다. "
                         "→ 이 데이터에서는 고개를 숙인 경우에 눈 감음이 더 많았다는 뜻이다.")
    return lines


def conclude(scores, train_acc, test, preds, has_webcam):
    """미리 정한 기준으로 프로그램에 쓸 방식을 고른다."""
    f1 = {m: s["F1"] for m, s in scores.items()}
    rule = f1["① 기준값 규칙"]
    lg, tr = f1["② 로지스틱 회귀"], f1["③ 결정 트리"]
    # 미리 정한 규칙: 두 머신러닝 모델의 F1 차이가 0.01 이하이면 설명하기 쉬운 결정 트리를 '대표'로 비교한다
    best_ml = "③ 결정 트리" if tr >= lg - TREE_TOLERANCE else "② 로지스틱 회귀"
    gain = f1[best_ml] - rule
    top = "② 로지스틱 회귀" if lg >= tr else "③ 결정 트리"  # F1이 가장 높은 머신러닝 모델
    max_gain = f1[top] - rule
    lines = [f"- 판단 기준 (결과를 보기 전에 정함): 머신러닝 모델의 F1이 규칙보다 **{MIN_F1_GAIN} 이상** 높으면 바꾼다. "
             f"두 머신러닝 모델의 차이가 {TREE_TOLERANCE} 이하이면, 규칙으로 옮기기 쉽고 설명하기 쉬운 **결정 트리**를 대표로 고른다.",
             f"- F1: 규칙 {rule:.3f}, 로지스틱 {lg:.3f}, 결정 트리 {tr:.3f}. "
             f"F1이 가장 높은 머신러닝 모델은 {top} (규칙보다 {max_gain:+.3f})."]
    if best_ml != top:
        lines.append(f"- 두 머신러닝 모델의 F1 차이가 {abs(lg - tr):.3f}로 {TREE_TOLERANCE} 이하라, 미리 정한 규칙에 따라 "
                     f"**{best_ml}를 대표로** 비교한다 (규칙보다 {gain:+.3f}).")
    if gain >= MIN_F1_GAIN:
        decision = best_ml
        lines.append(f"- **결론: 프로그램에 {best_ml} 방식을 쓴다.** 규칙보다 F1이 {gain:.3f} 높아 기준을 넘었다.")
        if best_ml == "③ 결정 트리":
            lines.append("- 결정 트리는 아래 '결정 트리 규칙'처럼 if 문 몇 줄로 바꿀 수 있어, 프로그램에 옮기기 쉽고 왜 그렇게 판단했는지 설명할 수 있다.")
        else:
            lines.append("- 로지스틱 회귀는 '가중치 × 숫자'의 합이라 프로그램에 식 한 줄로 옮길 수 있다 (표준화 평균·표준편차도 함께 옮겨야 함).")
    else:
        decision = "① 기준값 규칙"
        if max_gain < MIN_F1_GAIN:
            why = (f"대표 모델({gain:+.3f})로 비교해도, F1이 가장 높은 모델({max_gain:+.3f})로 비교해도 "
                   f"차이가 기준({MIN_F1_GAIN})보다 작다.")
        else:
            why = (f"대표 모델의 차이({gain:+.3f})가 기준({MIN_F1_GAIN})보다 작다. "
                   f"단, {top}만 보면 {max_gain:+.3f}로 기준을 넘는다는 점을 함께 밝힌다.")
        lines.append(f"- **결론: 지금의 기준값 규칙을 유지한다.** {why} "
                     "규칙이 더 단순하고, c 키 보정으로 사람마다 기준값을 맞출 수 있기 때문이다.")
    # 고개 숙임 상황 확인: 고른 방식이 '책 읽기'를 졸음으로 오판하거나 '고개 숙이고 감음'을 놓치는지
    for sit, what in (("head_down_closed", "고개 숙이고 눈 감음을 놓친 비율"), ("reading", "책 읽기를 감음으로 오판한 비율")):
        part = test[test["situation"] == sit]
        if len(part):
            rates = {m: (preds[m][part.index] != part["closed"]).mean()
                     for m in (decision, "(참고) 현재 프로그램 규칙")}
            lines.append(f"- {what}: 고른 방식({decision}) {rates[decision]:.1%}, 현재 프로그램 규칙 {rates['(참고) 현재 프로그램 규칙']:.1%}.")
    gap = train_acc.get("③ 결정 트리", 0) - scores["③ 결정 트리"]["정확도"]
    if gap > 0.05:
        lines.append(f"- 주의: 결정 트리의 훈련 정확도가 테스트보다 {gap:.1%} 높다 → 훈련 데이터에 맞춰진(과적합) 정도를 의심해야 한다.")
    if has_webcam:
        lines.append("- 한계: 웹캠 데이터는 한 사람(나)의 것이고 고개 각도는 보정 전 값이다. 다른 사람·다른 카메라에서는 다시 확인해야 한다.")
    else:
        lines.append("- 한계: 이번 학습·평가에는 CEW 사진만 썼고 웹캠 데이터는 없다. 사진은 대부분 정면 얼굴이라 "
                     "책 읽기(고개 숙임)·웃기·고개 숙이고 눈 감기 같은 실제 공부 상황은 평가하지 못했다. "
                     "→ 웹캠 데이터를 모은 뒤 다시 평가해야 한다 (추후 측정).")
    return decision, lines


def figures(plt, ko, scores, cms, tree, test, preds):
    T = (lambda k, e: k) if ko else (lambda k, e: e)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = list(scores)
    short = [n.split(" ", 1)[1] if ko else ["Rule 0.18", "Program rule", "Logistic", "Tree"][i] for i, n in enumerate(names)]

    # 그림 5: 혼동행렬
    fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 3.8))
    for ax, n, s in zip(axes, names, short):
        cm = cms[n]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels([T("뜸", "open"), T("감음", "closed")]); ax.set_yticklabels([T("뜸", "open"), T("감음", "closed")])
        ax.set_xlabel(T("예측", "Predicted")); ax.set_ylabel(T("정답", "Actual")); ax.set_title(s)
    fig.suptitle(T("혼동행렬 (테스트 데이터)", "Confusion matrices (test set)"))
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_confusion_matrices.png", dpi=150); plt.close(fig)

    # 그림 6: 모델 비교 막대
    fig, ax = plt.subplots(figsize=(9, 4))
    keys = ["정확도", "정밀도", "재현율", "F1"]
    x = np.arange(len(keys)); w = 0.8 / len(names)
    for i, (n, s) in enumerate(zip(names, short)):
        vals = [scores[n][k] for k in keys]
        bars = ax.bar(x + i * w, vals, w, label=s)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x + w * (len(names) - 1) / 2)
    ax.set_xticklabels(keys if ko else ["Accuracy", "Precision", "Recall", "F1"])
    ax.set_ylim(0, 1.1); ax.legend(fontsize=8, loc="lower right")
    ax.set_title(T("모델 성능 비교 (테스트 데이터, 양성 = 눈 감음)", "Model comparison (test set, positive = closed)"))
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig6_model_comparison.png", dpi=150); plt.close(fig)

    # 그림 7: 결정 트리 구조
    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(tree, feature_names=FEATURES, class_names=[T("뜸", "open"), T("감음", "closed")],
              filled=True, rounded=True, fontsize=8, ax=ax, impurity=False, proportion=False)
    ax.set_title(T("결정 트리 (깊이 3)", "Decision tree (depth 3)"))
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig7_decision_tree.png", dpi=150); plt.close(fig)

    # 그림 8: 상황별 정확도
    sits = list(test["situation"].unique())
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(sits)), 4))
    x = np.arange(len(sits))
    for i, (n, s) in enumerate(zip(names, short)):
        acc = [(preds[n][test.index[test["situation"] == st]] == test.loc[test["situation"] == st, "closed"]).mean() for st in sits]
        ax.bar(x + i * w, acc, w, label=s)
    ax.set_xticks(x + w * (len(names) - 1) / 2)
    ax.set_xticklabels([SITUATION_KO.get(st, st).split("(")[0] if ko else st for st in sits], fontsize=8)
    ax.set_ylim(0, 1.05); ax.set_ylabel(T("정확도", "Accuracy")); ax.legend(fontsize=8, loc="lower left")
    ax.set_title(T("상황별 정확도 (어디서 틀리는가)", "Accuracy by situation (where do models fail?)"))
    fig.tight_layout(); fig.savefig(FIG_DIR / "fig8_accuracy_by_situation.png", dpi=150); plt.close(fig)
    return ["fig5_confusion_matrices.png", "fig6_model_comparison.png", "fig7_decision_tree.png", "fig8_accuracy_by_situation.png"]


# ── 실행 ────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="눈 뜸/감음 분류 모델 비교")
    parser.add_argument("--include-highres", action="store_true",
                        help="CEW 고해상도도 함께 쓰기 (100×100과 같은 사진이면 데이터 누수 위험)")
    args = parser.parse_args()
    df = load(args.include_highres)
    if df.empty:
        print("[오류] 전처리된 데이터가 없습니다. 먼저 python tools/eda_report.py 를 실행하세요.")
        return 1
    if df["closed"].nunique() < 2:
        print("[오류] 눈 뜸과 눈 감음 데이터가 모두 있어야 합니다. (지금은 한 종류뿐)")
        return 1

    train_df, test, warnings = split(df)
    for w in warnings:
        print("[주의]", w)
    logistic, tree = train(train_df)

    preds = {
        "① 기준값 규칙": pd.Series(rule_predict(test), index=test.index),
        "(참고) 현재 프로그램 규칙": pd.Series(program_rule_predict(test), index=test.index),
        "② 로지스틱 회귀": pd.Series(logistic.predict(test[FEATURES]), index=test.index),
        "③ 결정 트리": pd.Series(tree.predict(test[FEATURES]), index=test.index),
    }
    y = test["closed"]
    scores = {m: metrics(y, p) for m, p in preds.items()}
    cms = {m: confusion_matrix(y, p, labels=[0, 1]) for m, p in preds.items()}
    train_acc = {"② 로지스틱 회귀": accuracy_score(train_df["closed"], logistic.predict(train_df[FEATURES])),
                 "③ 결정 트리": accuracy_score(train_df["closed"], tree.predict(train_df[FEATURES]))}
    errors = analyze_errors(test, preds)
    has_webcam = bool((df["dataset"] == "webcam").any())
    decision, conclusion = conclude(scores, train_acc, test, preds, has_webcam)
    reasons = why_better(tree, logistic, has_webcam)

    plt, ko = setup_font()
    made = figures(plt, ko, scores, cms, tree, test, preds)

    # 결과 문서
    stamp = f"> 자동 생성: {datetime.now():%Y-%m-%d %H:%M} · `python tools/train_models.py` · 무작위 시드 {SEED}\n"
    size = (pd.concat([train_df.assign(구분="훈련"), test.assign(구분="테스트")])
            .groupby(["구분", "situation"]).size().unstack(0, fill_value=0).reset_index()
            .rename(columns={"situation": "상황"}))
    size["상황"] = size["상황"].map(lambda s: SITUATION_KO.get(s, s))
    score_tab = pd.DataFrame([{"모델": m, **{k: f"{v:.3f}" for k, v in s.items()}} for m, s in scores.items()])
    cm_rows = []
    for m, cm in cms.items():
        tn, fp, fn, tp = cm.ravel()
        cm_rows.append({"모델": m, "뜸→뜸 (TN)": tn, "뜸→감음 (FP, 잘못된 경고)": fp,
                        "감음→뜸 (FN, 놓친 졸음)": fn, "감음→감음 (TP)": tp})
    sit_rows = []
    for sit, part in test.groupby("situation"):
        row = {"상황": SITUATION_KO.get(sit, sit), "개수": len(part)}
        for m, p in preds.items():
            row[m] = f"{(p[part.index] == part['closed']).mean():.1%}"
        sit_rows.append(row)
    coef = logistic[-1].coef_[0]
    coef_tab = pd.DataFrame({"입력": FEATURES, "가중치 (표준화 후)": np.round(coef, 3),
                             "뜻": ["+면 클수록 감음 쪽, -면 클수록 뜸 쪽"] * len(FEATURES)})

    text = ["# 모델 학습·평가 결과 (자동 생성)", "", stamp,
            "양성(찾아야 할 대상) = **눈 감음**. 입력 = " + ", ".join(f"`{f}`" for f in FEATURES) + " (기준값 규칙은 두 눈 평균 `ear`만 씀)", "",
            "## 1. 훈련/테스트 데이터", "", md_table(size), "",
            "웹캠은 10초 기록 단위로, 사진은 한 장 단위로 나눴다 (같은 기록의 비슷한 프레임이 훈련과 테스트에 섞이지 않게)."]
    text += [f"- 주의: {w}" for w in warnings]
    text += ["", "## 2. 성능 (테스트 데이터)", "", md_table(score_tab), "",
             f"훈련 정확도: 로지스틱 {train_acc['② 로지스틱 회귀']:.3f}, 결정 트리 {train_acc['③ 결정 트리']:.3f} (테스트와 차이가 크면 과적합)", "",
             "![모델 비교](figures/fig6_model_comparison.png)", "",
             "## 3. 혼동행렬", "", md_table(pd.DataFrame(cm_rows)), "",
             "![혼동행렬](figures/fig5_confusion_matrices.png)", "",
             "## 4. 상황별 정확도", "", md_table(pd.DataFrame(sit_rows)), "",
             "![상황별 정확도](figures/fig8_accuracy_by_situation.png)", "",
             "## 5. 틀린 사례 분석 (자동 생성 초안)", ""]
    text += [f"{i}. {e}" for i, e in enumerate(errors, 1)] if errors else ["모든 모델이 모든 상황에서 틀리지 않았다."]
    text += ["", "## 6. 모델이 배운 것", "", "### 로지스틱 회귀 가중치", "", md_table(coef_tab), "",
             "### 결정 트리 규칙", "", "```", export_text(tree, feature_names=FEATURES, decimals=3).rstrip(), "```", "",
             "(class 1 = 눈 감음, class 0 = 눈 뜸)", "", "![결정 트리](figures/fig7_decision_tree.png)", "",
             "### 왜 이런 결과가 나왔나", ""] + reasons + ["", "## 7. 결론: 프로그램에 쓸 방식", ""] + conclusion
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "model_results.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    print(f"[데이터] 훈련 {len(train_df)}개, 테스트 {len(test)}개")
    print(md_table(score_tab))
    print("\n[틀린 사례]")
    for e in errors:
        print(" - " + e.replace("**", ""))
    print("\n[왜]")
    for r in reasons:
        print(" " + r.replace("**", "").replace("`", ""))
    print("\n[결론]")
    for c in conclusion:
        print(" " + c.replace("**", ""))
    print(f"\n[저장] {OUT_DIR.relative_to(PROJECT_DIR)}/model_results.md, figures/{', '.join(made)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
