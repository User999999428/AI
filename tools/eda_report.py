"""데이터 구조 파악 → 전처리 → EDA 그래프 → 발견한 특징 (발표 자료 자동 생성).

데이터 수집 도구가 만든 '숫자 CSV'만 읽는다. 사진·영상은 전혀 쓰지 않는다.
    data/features/*.csv  ← tools/extract_photo_features.py (CEW 사진에서 뽑은 숫자)
    data/webcam/*.csv    ← tools/collect_webcam.py (내 웹캠 숫자)

[실행] 프로젝트 폴더(AI)에서 가상환경을 켠 뒤:
    python tools/eda_report.py

[결과]
    docs/presentation/generated/  ← 발표용 (숫자 요약과 그래프만 → GitHub에 올려도 됨)
        data_structure.md   데이터 구조 표 (출처, 샘플 수, 라벨별 수)
        preprocessing.md    전처리 단계별 전/후 비교 표, 결측값 표
        eda_findings.md     그래프에서 발견한 특징 (숫자가 들어간 초안)
        figures/*.png       EDA 그래프 4장
    data/processed/       ← 전처리 끝난 데이터 (다음 단계 '모델'에서 사용, GitHub에 안 올라감)
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from focuseye import config  # noqa: E402

FEATURE_DIR = PROJECT_DIR / "data" / "features"
WEBCAM_DIR = PROJECT_DIR / "data" / "webcam"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUT_DIR = PROJECT_DIR / "docs" / "presentation" / "generated"
FIG_DIR = OUT_DIR / "figures"

TRANSITION_S = 0.5  # 웹캠: 기록 시작 직후 0.5초는 자세를 잡는 중일 수 있어 뺀다
EAR_MIN, EAR_MAX = 0.0, 0.8  # 사람 눈에서 나올 수 없는 EAR은 이상치로 본다
TH_NORMAL = config.EAR_THRESHOLD  # 0.18
TH_HEAD_DOWN = config.HEAD_DOWN_EAR_THRESHOLD  # 0.10

SOURCES = {
    "cew_100": "CEW (Closed Eyes In The Wild) 100×100 얼굴 사진",
    "cew_highres": "CEW (Closed Eyes In The Wild) 고해상도 얼굴 사진",
    "webcam": "내 웹캠 (tools/collect_webcam.py, 숫자만 기록)",
}
LABEL_KO = {"open": "눈 뜸", "closed": "눈 감음", "reading": "책 읽기(고개 숙임, 눈 뜸)",
            "head_down_closed": "고개 숙이고 눈 감음", "smile": "웃기(눈 뜸)"}
WEBCAM_ORDER = ["open", "closed", "reading", "head_down_closed", "smile"]


# ── 한글 글꼴: 있으면 그래프에 한글, 없으면 영어 ─────────────────

def setup_font():
    import matplotlib
    matplotlib.use("Agg")  # 창 없이 그림 파일만 만든다
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    names = {f.name for f in font_manager.fontManager.ttflist}
    for font in ("Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Noto Sans CJK KR"):
        if font in names:
            plt.rcParams["font.family"] = font
            plt.rcParams["axes.unicode_minus"] = False  # 한글 글꼴에서 '-' 기호가 깨지는 문제 방지
            return plt, True
    return plt, False


def md_table(df):
    """표(DataFrame)를 마크다운 표 글자로 바꾼다 (tabulate 같은 추가 설치 없이)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


# ── 1. 데이터 읽기 ──────────────────────────────────────────

def load():
    photo = [pd.read_csv(p, encoding="utf-8-sig") for p in sorted(FEATURE_DIR.glob("*.csv"))]
    photo = pd.concat(photo, ignore_index=True) if photo else pd.DataFrame()
    cams = []
    for p in sorted(WEBCAM_DIR.glob("webcam_*.csv")):
        d = pd.read_csv(p, encoding="utf-8-sig")
        d["session"] = p.stem  # 어느 날 모은 기록인지
        cams.append(d)
    webcam = pd.concat(cams, ignore_index=True) if cams else pd.DataFrame()
    if not webcam.empty:
        webcam["dataset"] = "webcam"
    return photo, webcam


# ── 2. 전처리 (단계별로 몇 개 남는지 기록) ──────────────────────

def preprocess_photo(photo):
    steps = []  # (단계, 설명, {(dataset, label): 개수})

    def count(df, col=None):
        d = df if col is None else df[df[col] == 1]
        return d.groupby(["dataset", "label"]).size().to_dict()

    steps.append(("0. 원본", "raw", "라벨(open/closed)이 있는 사진 전체", count(photo)))
    steps.append(("1. 얼굴 찾기 (원본)", "face found", "사진 그대로 MediaPipe에 넣었을 때 얼굴을 찾은 수", count(photo, "found_raw")))
    steps.append(("2. + 여백 30%", "+ margin", "얼굴만 꽉 찬 사진 둘레에 가장자리 색을 늘여 붙임", count(photo, "found_margin")))
    steps.append(("3. + 작은 사진 확대", "+ upscale", "200픽셀보다 작으면 키움 (최종 특징은 이 단계 값)", count(photo, "found_final")))
    clean = photo[photo["found_final"] == 1].copy()  # 결측(얼굴 못 찾음) 제외
    steps.append(("4. 결측값 제외", "drop missing", "얼굴을 끝내 못 찾아 EAR이 빈 사진을 뺌", count(clean)))
    clean = clean[(clean["ear"] >= EAR_MIN) & (clean["ear"] <= EAR_MAX)]
    steps.append(("5. 이상치 제외", "drop outliers", f"EAR이 {EAR_MIN}~{EAR_MAX} 밖인 값을 뺌", count(clean)))
    return clean, steps


def preprocess_webcam(webcam):
    steps = []

    def count(df):
        return df.groupby(["dataset", "label"]).size().to_dict()

    steps.append(("0. 원본", "raw", "기록한 프레임 전체", count(webcam)))
    clean = webcam[webcam["face_found"] == 1].copy()
    steps.append(("1. 결측값 제외", "drop missing", "얼굴을 못 찾은 프레임(EAR 빈칸)을 뺌", count(clean)))
    clean = clean[clean["t_s"] >= TRANSITION_S]
    steps.append(("2. 자세 바꾸는 구간 제외", "drop transition", f"기록 시작 후 {TRANSITION_S}초는 아직 자세를 잡는 중일 수 있어 뺌", count(clean)))
    clean = clean[(clean["ear"] >= EAR_MIN) & (clean["ear"] <= EAR_MAX)]
    steps.append(("3. 이상치 제외", "drop outliers", f"EAR이 {EAR_MIN}~{EAR_MAX} 밖인 값을 뺌", count(clean)))
    return clean, steps


def steps_table(steps):
    keys = sorted({k for *_, c in steps for k in c})
    rows = []
    for name, name_en, desc, c in steps:
        row = {"단계": name, "step": name_en, "설명": desc}
        for ds, lab in keys:
            row[f"{ds} {lab}"] = c.get((ds, lab), 0)
        rows.append(row)
    return pd.DataFrame(rows), keys


def missing_table(df, cols):
    """열마다 빈칸(결측값) 개수."""
    return pd.DataFrame({"열": cols, "결측값 수": [int(df[c].isna().sum()) for c in cols],
                         "전체 행": [len(df)] * len(cols)})


# ── 3. 그래프 ───────────────────────────────────────────────

def figures(plt, ko, photo_raw, photo, webcam, photo_steps, webcam_steps):
    T = (lambda k, e: k) if ko else (lambda k, e: e)  # 한글 글꼴이 있으면 한글
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    made = []

    # 그림 1: 전처리 단계별로 남은 데이터 수
    if photo_steps:
        tab, keys = steps_table(photo_steps)
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(tab))
        width = 0.8 / max(len(keys), 1)
        for i, (ds, lab) in enumerate(keys):
            ax.bar(x + i * width, tab[f"{ds} {lab}"], width, label=f"{ds} {lab}")
        ax.set_xticks(x + width * (len(keys) - 1) / 2)
        ticks = [s.split(". ")[1] for s in tab["단계"]] if ko else list(tab["step"])
        ax.set_xticklabels(ticks, rotation=15, fontsize=8)
        ax.set_ylabel(T("사진 수", "Images"))
        ax.set_title(T("전처리 단계별로 남은 사진 수 (CEW)", "Images remaining after each preprocessing step (CEW)"))
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_preprocessing.png", dpi=150); plt.close(fig)
        made.append("fig1_preprocessing.png")

    # 그림 2: 눈 뜸/감음 EAR 분포 (사진 데이터)
    if not photo.empty:
        sets = list(photo["dataset"].unique())
        fig, axes = plt.subplots(1, len(sets), figsize=(6 * len(sets), 4), squeeze=False)
        bins = np.linspace(0, 0.6, 61)
        for ax, ds in zip(axes[0], sets):
            d = photo[photo["dataset"] == ds]
            for lab, color in (("open", "#2e9e44"), ("closed", "#d62728")):
                e = d[d["label"] == lab]["ear"]
                if len(e):
                    ax.hist(e, bins=bins, alpha=0.6, color=color, label=f"{LABEL_KO[lab] if ko else lab} (n={len(e)})")
            ax.axvline(TH_NORMAL, color="black", linestyle="--", label=T(f"평소 기준 {TH_NORMAL:.2f}", f"threshold {TH_NORMAL:.2f}"))
            ax.axvline(TH_HEAD_DOWN, color="gray", linestyle=":", label=T(f"고개 숙임 기준 {TH_HEAD_DOWN:.2f}", f"head-down {TH_HEAD_DOWN:.2f}"))
            ax.set_xlabel("EAR"); ax.set_ylabel(T("사진 수", "Images"))
            ax.set_title(T(f"눈 뜸/감음 EAR 분포 ({ds})", f"EAR distribution: open vs closed ({ds})"))
            ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_ear_hist_cew.png", dpi=150); plt.close(fig)
        made.append("fig2_ear_hist_cew.png")

    # 그림 3: CEW와 내 웹캠 비교 (상자 그림)
    groups, names = [], []
    for ds in (photo["dataset"].unique() if not photo.empty else []):
        for lab in ("open", "closed"):
            e = photo[(photo["dataset"] == ds) & (photo["label"] == lab)]["ear"]
            if len(e):
                groups.append(e); names.append(f"{ds}\n{LABEL_KO[lab] if ko else lab}")
    for lab in WEBCAM_ORDER:
        e = webcam[webcam["label"] == lab]["ear"] if not webcam.empty else []
        if len(e):
            groups.append(e); names.append(f"webcam\n{LABEL_KO[lab].split('(')[0] if ko else lab}")
    if groups:
        fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(groups)), 4.5))
        ax.boxplot(groups, showfliers=False)
        ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(names, fontsize=8)
        ax.axhline(TH_NORMAL, color="black", linestyle="--", label=T(f"평소 기준 {TH_NORMAL:.2f}", f"threshold {TH_NORMAL:.2f}"))
        ax.axhline(TH_HEAD_DOWN, color="gray", linestyle=":", label=T(f"고개 숙임 기준 {TH_HEAD_DOWN:.2f}", f"head-down {TH_HEAD_DOWN:.2f}"))
        ax.set_ylabel("EAR")
        if webcam.empty:  # 웹캠 데이터가 없으면 제목도 사실대로
            ax.set_title(T("CEW 사진의 EAR 비교 (웹캠 데이터는 아직 없음)", "EAR: CEW photos (no webcam data yet)"))
        else:
            ax.set_title(T("CEW 사진과 내 웹캠의 EAR 비교", "EAR: CEW photos vs my webcam"))
        ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_cew_vs_webcam.png", dpi=150); plt.close(fig)
        made.append("fig3_cew_vs_webcam.png")

    # 그림 4: 고개 위아래 각도(pitch)와 EAR
    if not webcam.empty or not photo.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        if not photo.empty:
            ax.scatter(photo["head_pitch"], photo["ear"], s=4, color="lightgray", label=T("CEW 사진", "CEW photos"))
        colors = {"open": "#2e9e44", "closed": "#d62728", "reading": "#3b7dd8",
                  "head_down_closed": "#8e44ad", "smile": "#f39c12"}
        for lab in WEBCAM_ORDER:
            d = webcam[webcam["label"] == lab] if not webcam.empty else pd.DataFrame()
            if len(d):
                ax.scatter(d["head_pitch"], d["ear"], s=6, alpha=0.5, color=colors[lab],
                           label=f"webcam {LABEL_KO[lab].split('(')[0] if ko else lab}")
        ax.axhline(TH_NORMAL, color="black", linestyle="--", linewidth=1)
        ax.axhline(TH_HEAD_DOWN, color="gray", linestyle=":", linewidth=1)
        ax.axvline(-config.HEAD_DOWN_DEG, color="purple", linestyle="--", linewidth=1,
                   label=T(f"고개 숙임 기준 -{config.HEAD_DOWN_DEG}°", f"head-down -{config.HEAD_DOWN_DEG} deg"))
        ax.set_xlabel(T("고개 위아래 각도 pitch (도, -는 숙임, 보정 전 값)", "Head pitch (deg, negative = down, uncalibrated)"))
        ax.set_ylabel("EAR")
        ax.set_title(T("고개 각도에 따른 EAR", "EAR by head pitch"))
        ax.legend(fontsize=8, markerscale=3)
        fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_pitch_vs_ear.png", dpi=150); plt.close(fig)
        made.append("fig4_pitch_vs_ear.png")
    return made


# ── 4. 발견한 특징 (숫자로 자동 작성한 초안) ─────────────────────

def compare(a, b, small=0.02):
    """두 중앙값을 비교해 '작아진다 / 커진다 / 거의 같다'를 고른다 (차이가 small보다 작으면 같다고 봄)."""
    diff = b - a
    if diff < -small:
        return "작아진다"
    if diff > small:
        return "커진다"
    return "거의 차이가 없다"


def findings(photo, webcam):
    """그래프에서 읽을 수 있는 특징을 숫자로 계산해 문장으로 만든다.

    결론(굵은 글씨)도 숫자를 보고 정한다. 데이터가 예상과 다르면 문장도 다르게 나온다.
    """
    out = []
    med = lambda s: float(np.median(s))  # noqa: E731
    for ds in (photo["dataset"].unique() if not photo.empty else []):
        d = photo[photo["dataset"] == ds]
        o, c = d[d["label"] == "open"]["ear"], d[d["label"] == "closed"]["ear"]
        if len(o) and len(c):
            wrong_open, wrong_closed = (o < TH_NORMAL).mean(), (c >= TH_NORMAL).mean()
            if max(wrong_open, wrong_closed) < 0.1:
                head = "눈 뜸과 눈 감음의 EAR은 뚜렷하게 나뉜다"
            elif max(wrong_open, wrong_closed) < 0.3:
                head = "눈 뜸과 눈 감음의 EAR은 대체로 나뉘지만 겹치는 부분이 있다"
            else:
                head = "눈 뜸과 눈 감음의 EAR이 많이 겹친다"
            out.append(f"**[{ds}] {head}.** 눈 뜸 중앙값 {med(o):.3f}, 눈 감음 중앙값 {med(c):.3f}. "
                       f"평소 기준값 {TH_NORMAL:.2f}을 쓰면 눈 뜬 사진의 {wrong_open:.1%}가 '감음'으로, "
                       f"눈 감은 사진의 {wrong_closed:.1%}가 '뜸'으로 잘못 분류된다 (그림 2).")
        elif len(c):
            out.append(f"**[{ds}] 눈 감은 사진의 EAR 분포.** 중앙값 {med(c):.3f}, "
                       f"{TH_NORMAL:.2f} 미만 {(c < TH_NORMAL).mean():.1%}, {TH_HEAD_DOWN:.2f} 미만 {(c < TH_HEAD_DOWN).mean():.1%} (그림 2). "
                       f"눈 뜬 사진이 없어 두 분포의 겹침은 알 수 없다.")
    if not photo.empty:
        # 사진 데이터에 '고개를 숙인 얼굴'이 얼마나 있나 → 책 읽기 상황을 사진으로 분석할 수 있는지
        down = (photo["head_pitch"] < -config.HEAD_DOWN_DEG).mean()
        head = "사진 데이터에는 고개를 숙인 얼굴이 드물다" if down < 0.05 else "사진 데이터에도 고개를 숙인 얼굴이 꽤 있다"
        out.append(f"**{head}.** 고개를 {config.HEAD_DOWN_DEG}° 넘게 숙인(pitch < -{config.HEAD_DOWN_DEG}°) 사진은 "
                   f"{down:.1%}이다 (그림 4)."
                   + (" 그래서 사진만으로는 '책을 읽으려고 고개를 숙였을 때'를 분석하기 어렵다 → 웹캠 데이터가 필요하다."
                      if down < 0.05 else ""))
    if not webcam.empty:
        wc = webcam[webcam["label"] == "closed"]["ear"]
        pc = photo[photo["label"] == "closed"]["ear"] if not photo.empty else pd.Series(dtype=float)
        if len(wc) and len(pc):
            word = {"커진다": "크다", "작아진다": "작다", "거의 차이가 없다": "비슷하다"}[compare(med(pc), med(wc))]
            note = (" 사진 데이터로 정한 기준값이 내 환경에서는 맞지 않을 수 있어, 사람별 보정(c 키)이 필요하다는 근거가 된다."
                    if word != "비슷하다" else "")
            out.append(f"**내 웹캠의 눈 감은 EAR은 CEW 사진보다 {word}.** 웹캠 감음 중앙값 {med(wc):.3f} vs "
                       f"CEW 감음 중앙값 {med(pc):.3f}.{note} (그림 3)")
        r, o = webcam[webcam["label"] == "reading"], webcam[webcam["label"] == "open"]
        if len(r) and len(o):
            out.append(f"**고개를 숙여 책을 보면 (눈을 떠도) EAR이 {compare(med(o['ear']), med(r['ear']))}.** "
                       f"화면 볼 때 중앙값 {med(o['ear']):.3f} → 책 읽을 때 {med(r['ear']):.3f} "
                       f"(고개 pitch 중앙값 {med(o['head_pitch']):+.0f}° → {med(r['head_pitch']):+.0f}°). "
                       f"책 읽는 프레임의 {(r['ear'] < TH_NORMAL).mean():.1%}가 평소 기준({TH_NORMAL:.2f})으로는 '감음'으로 판단된다 (그림 4).")
        hd = webcam[webcam["label"] == "head_down_closed"]
        if len(r) and len(hd):
            low_r, high_hd = np.percentile(r["ear"], 5), np.percentile(hd["ear"], 95)
            gap = ("두 값 사이에 빈틈이 있어 그 사이로 기준값을 정할 수 있다" if high_hd < low_r
                   else "두 범위가 겹쳐서 EAR 하나만으로는 완벽히 나눌 수 없다")
            out.append(f"**고개 숙임 상태의 '책 읽기(눈 뜸)'와 '눈 감음' 경계: {gap}.** 책 읽기 하위 5% {low_r:.3f}, "
                       f"고개 숙이고 눈 감음 상위 5% {high_hd:.3f}. 지금 고개 숙임 기준값 {TH_HEAD_DOWN:.2f}은 "
                       f"고개 숙이고 감은 프레임의 {(hd['ear'] < TH_HEAD_DOWN).mean():.1%}를 '감음'으로 잡는다 (그림 4).")
        sm = webcam[webcam["label"] == "smile"]
        if len(sm) and len(o):
            out.append(f"**웃으면 (눈을 떠도) EAR이 {compare(med(o['ear']), med(sm['ear']))}.** "
                       f"화면 볼 때 {med(o['ear']):.3f} → 웃을 때 {med(sm['ear']):.3f}, "
                       f"웃는 프레임의 {(sm['ear'] < TH_NORMAL).mean():.1%}가 기준 {TH_NORMAL:.2f} 미만 (그림 3).")
    return out


# ── 실행 ────────────────────────────────────────────────────

def main():
    photo_raw, webcam_raw = load()
    if photo_raw.empty and webcam_raw.empty:
        print("[오류] 분석할 데이터가 없습니다. 먼저 아래 중 하나를 실행하세요.")
        print("  python tools/extract_photo_features.py   (CEW 사진 → data/features/)")
        print("  python tools/collect_webcam.py           (내 웹캠 → data/webcam/)")
        return 1

    photo, photo_steps = preprocess_photo(photo_raw) if not photo_raw.empty else (pd.DataFrame(), [])
    webcam, webcam_steps = preprocess_webcam(webcam_raw) if not webcam_raw.empty else (pd.DataFrame(), [])

    # 전처리 끝난 데이터 저장 (data/ 안 → GitHub에 안 올라감, 다음 단계 모델에서 사용)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not photo.empty:
        photo.drop(columns=["file"]).to_csv(PROCESSED_DIR / "photo_clean.csv", index=False, encoding="utf-8-sig")
    if not webcam.empty:
        webcam.to_csv(PROCESSED_DIR / "webcam_clean.csv", index=False, encoding="utf-8-sig")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = f"> 자동 생성: {datetime.now():%Y-%m-%d %H:%M} · `python tools/eda_report.py`\n"
    value_cols = ["ear_left", "ear_right", "ear", "head_yaw", "head_pitch", "head_roll", "iris_h", "iris_v"]

    # (1) 데이터 구조 표
    rows = []
    for name, raw in (("photo", photo_raw), ("webcam", webcam_raw)):
        if raw.empty:
            continue
        for ds, d in raw.groupby("dataset"):
            labels = ", ".join(f"{lab} {n}" for lab, n in d["label"].value_counts().sort_index().items())
            rows.append({"데이터": ds, "출처": SOURCES.get(ds, ds), "샘플 수(행)": len(d),
                         "열(변수) 수": d.shape[1], "샘플 단위": "사진 1장" if name == "photo" else "웹캠 1프레임",
                         "라벨별 수": labels})
    text = ["# 데이터 구조 (자동 생성)", "", stamp, md_table(pd.DataFrame(rows)), ""]
    if not webcam_raw.empty:
        takes = webcam_raw.groupby("label")["take"].nunique()
        text += ["웹캠 기록 횟수(10초 단위): " + ", ".join(f"{lab} {n}번" for lab, n in takes.items()), ""]
    text += ["열(변수)의 뜻은 [02_data_structure.md](../02_data_structure.md)를 보세요.", ""]
    (OUT_DIR / "data_structure.md").write_text("\n".join(text), encoding="utf-8")

    # (2) 전처리 표
    text = ["# 전처리 전/후 비교 (자동 생성)", "", stamp]
    for title, steps, raw, clean in (("사진 데이터 (CEW)", photo_steps, photo_raw, photo),
                                     ("웹캠 데이터", webcam_steps, webcam_raw, webcam)):
        if not steps:
            continue
        tab, _ = steps_table(steps)
        text += [f"## {title}", "", "### 단계별로 남은 수", "", md_table(tab.drop(columns=["step"])), "",
                 "### 결측값 (전처리 전 → 후)", "",
                 md_table(missing_table(raw, value_cols).merge(
                     missing_table(clean, value_cols), on="열", suffixes=(" (전)", " (후)"))), ""]
        if not clean.empty:
            desc = clean.groupby(["dataset", "label"])["ear"].describe()[["count", "mean", "50%", "std", "min", "max"]].round(3)
            desc["count"] = desc["count"].astype(int)
            desc = desc.rename(columns={"count": "개수", "mean": "평균", "50%": "중앙값", "std": "표준편차", "min": "최소", "max": "최대"})
            text += ["### 전처리 후 EAR 요약", "", md_table(desc.reset_index()), ""]
    (OUT_DIR / "preprocessing.md").write_text("\n".join(text), encoding="utf-8")

    # (3) 그래프 + (4) 발견한 특징
    plt, ko = setup_font()
    made = figures(plt, ko, photo_raw, photo, webcam, photo_steps, webcam_steps)
    found = findings(photo, webcam)
    text = ["# EDA: 그래프에서 발견한 특징 (자동 생성 초안)", "", stamp,
            "> 숫자는 데이터에서 자동으로 계산했습니다. 발표 전에 그래프와 함께 확인하고 문장을 다듬으세요.", ""]
    text += [f"![{m}](figures/{m})" for m in made] + [""]
    text += [f"{i}. {s}" for i, s in enumerate(found, 1)] if found else ["(특징을 계산할 만큼 데이터가 없습니다)"]
    (OUT_DIR / "eda_findings.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    print(f"[완료] 사진 {len(photo)}개, 웹캠 {len(webcam)}프레임 (전처리 후)")
    print(f"  그래프: {', '.join(made) if made else '없음'}  (그래프 글자: {'한글' if ko else '영어 - 한글 글꼴 없음'})")
    print(f"  결과: {OUT_DIR.relative_to(PROJECT_DIR)}/  (data_structure.md, preprocessing.md, eda_findings.md, figures/)")
    print("  발견한 특징:")
    for s in found:
        print("   - " + s.replace("**", ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
