"""내 웹캠으로 '숫자만' 모으는 도구 (데이터 수집 (나)).

숫자 키를 누르면 3초 카운트다운 뒤 10초 동안, 매 프레임의 숫자에 그 라벨을 붙여 CSV에 저장한다.
사진·영상은 절대 저장하지 않는다. (화면에 보여 주기만 함)

[키]
    1 = open             화면을 보며 눈 뜸
    2 = closed           화면 쪽을 향한 채 눈 감음
    3 = reading          고개를 숙여 책·공책 읽기 (눈 뜸)
    4 = head_down_closed 고개를 숙인 채 눈 감음 (졸음 흉내)
    5 = smile            화면을 보며 활짝 웃기 (눈 뜸)
    스페이스 = 지금 기록 취소,  q = 종료

[왜 '누르고 있는 동안'이 아니라 '한 번 누르면 10초'인가]
    OpenCV는 키를 '뗀' 순간을 알 수 없고, 키를 누르고 있을 때 반복 입력 간격도 컴퓨터마다 달라서
    정확하지 않다. 카운트다운 3초 동안 자세(눈 감기, 책 보기)를 잡은 뒤 기록하면 라벨도 더 정확하다.

[실행] 프로젝트 폴더(AI)에서 가상환경을 켠 뒤:
    python tools/collect_webcam.py
    python tools/collect_webcam.py --seconds 15 --camera 1

[결과] data/webcam/webcam_날짜_시각.csv  (내 얼굴 숫자 기록이라 data/ 안에 둠 → GitHub에 안 올라감)
    한 줄 = 한 프레임. 얼굴을 못 찾은 프레임도 face_found=0으로 남긴다 (전처리 단계에서 처리).
"""

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from focuseye.eye_state import SCREEN_LEFT_EYE, SCREEN_RIGHT_EYE, eye_aspect_ratio, eye_points  # noqa: E402
from focuseye.face_tracker import FaceTracker  # noqa: E402
from focuseye.head_gaze import head_angles, iris_ratios  # noqa: E402

LABELS = {
    ord("1"): ("open", "Look at screen, eyes OPEN"),
    ord("2"): ("closed", "Face the screen, eyes CLOSED"),
    ord("3"): ("reading", "Head DOWN, read a book (eyes open)"),
    ord("4"): ("head_down_closed", "Head DOWN, eyes CLOSED"),
    ord("5"): ("smile", "Look at screen, big SMILE"),
}
COUNTDOWN = 3.0
OUT_DIR = PROJECT_DIR / "data" / "webcam"
FIELDS = ["take", "label", "t_s", "face_found", "ear_left", "ear_right", "ear",
          "head_yaw", "head_pitch", "head_roll", "iris_h", "iris_v"]
WINDOW = "FocusEye+ data collector"


def measure(face, matrix, w, h):
    """얼굴 한 개에서 숫자들을 계산한다 (흔들림 줄이기 없이 '날것' 그대로)."""
    ear_l = eye_aspect_ratio(eye_points(face, SCREEN_LEFT_EYE, w, h))
    ear_r = eye_aspect_ratio(eye_points(face, SCREEN_RIGHT_EYE, w, h))
    yaw, pitch, roll = head_angles(matrix)
    ih, iv = iris_ratios(face, w, h)
    return {"ear_left": ear_l, "ear_right": ear_r, "ear": (ear_l + ear_r) / 2,
            "head_yaw": yaw, "head_pitch": pitch, "head_roll": roll, "iris_h": ih, "iris_v": iv}


def put(frame, text, y, scale=0.6, color=(255, 255, 255), thick=2):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def main():
    parser = argparse.ArgumentParser(description="웹캠으로 라벨 붙은 숫자 데이터 모으기")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=10.0, help="한 번 기록하는 시간 (기본 10초)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[오류] {args.camera}번 웹캠을 열 수 없습니다.")
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"webcam_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
    f = open(path, "w", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(f, fieldnames=FIELDS, restval="")
    writer.writeheader()
    print(f"[기록] 숫자만 저장합니다 (사진·영상 저장 안 함): {path.relative_to(PROJECT_DIR)}")
    print("[키] 1 눈 뜸 / 2 눈 감음 / 3 책 읽기 / 4 고개 숙이고 눈 감음 / 5 웃기 / 스페이스 취소 / q 종료")

    take = 0
    mode, label, guide, mode_start = "idle", None, "", 0.0  # idle → countdown → recording → idle
    counts = {lab: 0 for lab, _ in LABELS.values()}  # 라벨별로 저장한 프레임 수
    take_rows = []  # 지금 기록 중인 줄들. 10초를 다 채우면 파일에 쓰고, 취소하면 버린다
    exit_code = 0
    try:
        with FaceTracker() as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[오류] 웹캠 영상을 읽지 못했습니다.")
                    exit_code = 1
                    break
                frame = cv2.flip(frame, 1)  # 거울 화면 (main.py와 같은 조건으로 측정)
                h, w = frame.shape[:2]
                now = time.monotonic()
                result = tracker.process(frame)
                found = bool(result.face_landmarks)
                values = measure(result.face_landmarks[0], result.facial_transformation_matrixes[0], w, h) if found else None

                # 상태 바꾸기: 카운트다운이 끝나면 기록 시작, 기록 시간이 끝나면 멈춤
                if mode == "countdown" and now - mode_start >= COUNTDOWN:
                    mode, mode_start = "recording", now
                    take += 1
                    take_rows = []
                elif mode == "recording" and now - mode_start >= args.seconds:
                    mode = "idle"
                    writer.writerows(take_rows)  # 끝까지 기록한 것만 파일에 쓴다
                    f.flush()
                    counts[label] += len(take_rows)
                    print(f"  [{take}번째] {label} {len(take_rows)}프레임 저장 (지금까지 {label} {counts[label]}프레임)")

                # 기록 중이면 한 줄 모으기 (얼굴을 못 찾아도 face_found=0으로 남김 → 전처리에서 처리)
                if mode == "recording":
                    row = {"take": take, "label": label, "t_s": round(now - mode_start, 3), "face_found": int(found)}
                    if values:
                        row.update({k: round(v, 4) for k, v in values.items()})
                    take_rows.append(row)

                # 화면 표시 (저장 안 함)
                if values:
                    put(frame, f"EAR {values['ear']:.2f}   head pitch {values['head_pitch']:+.0f}  yaw {values['head_yaw']:+.0f}", 30)
                else:
                    put(frame, "Face: NOT FOUND", 30, color=(0, 0, 255))
                if mode == "idle":
                    put(frame, "Press 1 open / 2 closed / 3 reading / 4 head-down closed / 5 smile", 60, 0.5)
                elif mode == "countdown":
                    put(frame, f"[{label}] {guide}", 70, 0.7, (0, 255, 255))
                    put(frame, f"Get ready... {COUNTDOWN - (now - mode_start):.0f}", 110, 1.2, (0, 255, 255), 3)
                else:
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)  # 빨간 테두리 = 기록 중
                    put(frame, f"REC [{label}] {guide}", 70, 0.7, (0, 0, 255))
                    put(frame, f"{args.seconds - (now - mode_start):.1f}s left", 110, 1.0, (0, 0, 255), 3)
                put(frame, "  ".join(f"{k}:{v}" for k, v in counts.items()), h - 15, 0.45, (200, 200, 200), 1)
                cv2.imshow(WINDOW, frame)

                key = cv2.waitKey(1) & 0xFF
                if key in LABELS and mode == "idle":
                    (label, guide), mode, mode_start = LABELS[key], "countdown", now
                elif key == ord(" ") and mode != "idle":
                    print(f"  [취소] {label} - 이번 기록은 저장하지 않았습니다")
                    mode, take_rows = "idle", []
                elif key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        f.close()
        cap.release()
        cv2.destroyAllWindows()
    print(f"\n[저장 완료] {path.relative_to(PROJECT_DIR)}")
    print("  라벨별 프레임 수: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print("다음 단계: python tools/eda_report.py  (표와 그래프 만들기)")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
