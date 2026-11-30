"""사진 데이터셋(CEW 등)에서 '숫자'만 뽑아 CSV로 저장하기 (데이터 수집 (가)).

사진마다 얼굴을 찾아 EAR(눈 뜬 정도), 고개 각도, 눈동자 위치를 계산한다.
사진은 메모리에서 분석만 하고 저장하지 않는다.

[사용법] 프로젝트 폴더(AI)에서 가상환경을 켠 뒤:
    python tools/extract_photo_features.py --list      ← 어떤 데이터를 처리할지 먼저 확인
    python tools/extract_photo_features.py             ← data/ 안의 CEW 폴더 모두 처리

    기본으로 찾는 폴더 (있는 것만 처리):
      data/dataset_B_FacialImages/                  → 이름 'cew_100'   (100×100 버전)
      data/dataset_B_FacialImages_highResolution/   → 이름 'cew_highres'
    다른 폴더:  --data data/폴더 --name 이름

[전처리 단계별 얼굴 찾기] (전/후 비교 표에 쓰임)
    1) 원본 그대로
    2) + 둘레에 여백 30% 붙이기      (얼굴만 꽉 차게 잘린 사진은 MediaPipe가 얼굴을 잘 못 찾음)
    3) + 작은 사진은 크게 키우기     (가로·세로가 200픽셀보다 작으면 200픽셀 이상으로)
    최종 값(EAR, 각도)은 3) 결과로 계산한다. EAR·각도는 비율이라 여백·크기를 바꿔도 변하지 않는다.

[결과] data/features/<이름>.csv  (데이터셋 파일 이름이 들어 있어서 data/ 안에 둠 → GitHub에 안 올라감)
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "tools"))

from eval_ear_photos import add_margin, find_images, label_from_path, read_image  # noqa: E402
from focuseye.eye_state import SCREEN_LEFT_EYE, SCREEN_RIGHT_EYE, eye_aspect_ratio, eye_points  # noqa: E402
from focuseye.face_tracker import FaceTracker  # noqa: E402
from focuseye.head_gaze import head_angles, iris_ratios  # noqa: E402

DATA_DIR = PROJECT_DIR / "data"
OUT_DIR = DATA_DIR / "features"
DEFAULT_SETS = {  # 이름: 폴더
    "cew_100": DATA_DIR / "dataset_B_FacialImages",
    "cew_highres": DATA_DIR / "dataset_B_FacialImages_highResolution",
}
MARGIN = 0.3
MIN_SIZE = 200

FIELDS = ["dataset", "file", "label", "width", "height",
          "found_raw", "found_margin", "found_final",
          "ear_left", "ear_right", "ear", "head_yaw", "head_pitch", "head_roll", "iris_h", "iris_v"]


def upscale(img, min_size=MIN_SIZE):
    """사진이 너무 작으면 크게 키운다 (메모리에서만). 작은 얼굴은 점을 정확히 찾기 어렵기 때문."""
    h, w = img.shape[:2]
    if min(h, w) >= min_size:
        return img
    scale = min_size / min(h, w)
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_CUBIC)


def features(tracker, img):
    """사진 한 장에서 숫자들을 계산한다. 얼굴을 못 찾으면 None."""
    h, w = img.shape[:2]
    result = tracker.process(img)
    if not result.face_landmarks:
        return None
    face = result.face_landmarks[0]
    ear_l = eye_aspect_ratio(eye_points(face, SCREEN_LEFT_EYE, w, h))
    ear_r = eye_aspect_ratio(eye_points(face, SCREEN_RIGHT_EYE, w, h))
    yaw, pitch, roll = head_angles(result.facial_transformation_matrixes[0])
    ih, iv = iris_ratios(face, w, h)
    return {"ear_left": ear_l, "ear_right": ear_r, "ear": (ear_l + ear_r) / 2,
            "head_yaw": yaw, "head_pitch": pitch, "head_roll": roll, "iris_h": ih, "iris_v": iv}


def process(name, root, tracker):
    images = [p for p in find_images(root)]
    labelled = [(p, label_from_path(p, root)) for p in images]
    labelled = [(p, lab) for p, lab in labelled if lab is not None]
    print(f"\n[{name}] {root.relative_to(PROJECT_DIR)}  사진 {len(labelled)}장 (라벨 없는 사진 {len(images) - len(labelled)}장 제외)")
    rows = []
    for i, (path, label) in enumerate(labelled, 1):
        img = read_image(path)
        row = {"dataset": name, "file": str(path.relative_to(root)), "label": label,
               "width": "", "height": "", "found_raw": 0, "found_margin": 0, "found_final": 0}
        if img is not None:
            row["height"], row["width"] = img.shape[:2]
            row["found_raw"] = int(features(tracker, img) is not None)          # 1) 원본
            margin_img = add_margin(img, MARGIN)
            row["found_margin"] = int(features(tracker, margin_img) is not None)  # 2) + 여백
            final = features(tracker, upscale(margin_img))                       # 3) + 확대
            if final is not None:
                row["found_final"] = 1
                row.update({k: round(v, 4) for k, v in final.items()})
        rows.append(row)
        if i % 200 == 0 or i == len(labelled):
            print(f"  {i}/{len(labelled)}장 완료")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{name}.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    for label in ("open", "closed"):
        part = [r for r in rows if r["label"] == label]
        if part:
            print(f"  {label}: {len(part)}장 → 얼굴 찾음 원본 {sum(r['found_raw'] for r in part)}"
                  f" / +여백 {sum(r['found_margin'] for r in part)} / +확대 {sum(r['found_final'] for r in part)}")
    print(f"  [저장] {out.relative_to(PROJECT_DIR)} (숫자만, 사진 저장 안 함)")


def main():
    parser = argparse.ArgumentParser(description="사진 데이터셋에서 숫자 특징 뽑기")
    parser.add_argument("--data", type=Path, help="사진 폴더 (없으면 기본 CEW 폴더들)")
    parser.add_argument("--name", help="데이터 이름 (--data와 함께)")
    parser.add_argument("--list", action="store_true", help="처리할 폴더와 사진 수만 보기")
    args = parser.parse_args()

    if args.data:
        sets = {args.name or args.data.name: args.data.resolve()}
    else:
        sets = {n: p for n, p in DEFAULT_SETS.items() if p.is_dir()}
    if not sets:
        print("[오류] 처리할 데이터 폴더가 없습니다. CEW를 data/ 안에 압축 해제했는지 확인하세요.")
        for n, p in DEFAULT_SETS.items():
            print(f"  찾는 위치: {p.relative_to(PROJECT_DIR)}  ({n})")
        return 1

    for name, root in sets.items():
        imgs = find_images(root)
        counts = {"open": 0, "closed": 0, None: 0}
        for p in imgs:
            counts[label_from_path(p, root)] += 1
        print(f"[{name}] {root}  눈 뜸 {counts['open']}장, 눈 감음 {counts['closed']}장, 구분 불가 {counts[None]}장")
    if args.list:
        return 0

    with FaceTracker(image_mode=True) as tracker:
        for name, root in sets.items():
            process(name, root, tracker)
    print("\n다음 단계: python tools/eda_report.py  (표와 그래프 만들기)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
