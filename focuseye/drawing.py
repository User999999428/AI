"""화면에 그리기 담당 모듈.

랜드마크(얼굴 점)와 상태 글자를 웹캠 화면 위에 그린다.
"""

import math

import cv2
import numpy as np
from mediapipe.tasks.python import vision

_draw = vision.drawing_utils
_styles = vision.drawing_styles
_conn = vision.FaceLandmarksConnections


def draw_face_landmarks(frame, face_landmarks):
    """얼굴 한 개의 랜드마크를 화면에 그린다.

    - 얼굴 그물망(tesselation): 얼굴 전체를 덮는 얇은 선
    - 윤곽(contours): 눈, 눈썹, 입, 얼굴 테두리
    - 홍채(iris): 눈동자
    """
    # 1) 얼굴 그물망
    _draw.draw_landmarks(
        image=frame,
        landmark_list=face_landmarks,
        connections=_conn.FACE_LANDMARKS_TESSELATION,
        landmark_drawing_spec=None,  # 점은 그리지 않고 선만 그린다
        connection_drawing_spec=_styles.get_default_face_mesh_tesselation_style(),
    )
    # 2) 눈·눈썹·입·얼굴 윤곽
    _draw.draw_landmarks(
        image=frame,
        landmark_list=face_landmarks,
        connections=_conn.FACE_LANDMARKS_CONTOURS,
        landmark_drawing_spec=None,
        connection_drawing_spec=_styles.get_default_face_mesh_contours_style(),
    )
    # 3) 양쪽 눈동자
    _draw.draw_landmarks(
        image=frame,
        landmark_list=face_landmarks,
        connections=_conn.FACE_LANDMARKS_LEFT_IRIS + _conn.FACE_LANDMARKS_RIGHT_IRIS,
        landmark_drawing_spec=None,
        connection_drawing_spec=_styles.get_default_face_mesh_iris_connections_style(),
    )


def draw_eye_points(frame, points_list):
    """EAR 계산에 쓰는 눈 점(눈마다 6개)을 노란 점으로 표시한다.

    어떤 점으로 계산하는지 눈으로 확인할 수 있게 하려는 것.
    """
    for points in points_list:
        for x, y in points:
            cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 255), -1)  # 노란색


def draw_eye_state(frame, state):
    """EAR 숫자, 눈 상태, EAR 막대그래프를 왼쪽에 표시한다."""
    ear_threshold = state.threshold_used  # 고개를 숙였으면 더 엄격한 값이 들어 있다
    # 1) EAR 숫자: 평균값과 각 눈의 값, 기준값
    cv2.putText(
        frame,
        f"EAR: {state.ear:.2f}  (L {state.ear_left:.2f} / R {state.ear_right:.2f})",
        (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
    )

    # 2) 눈 상태: 뜸(초록) / 감음(주황) + 감은 시간
    if state.is_closed:
        text, color = f"Eyes: CLOSED {state.closed_seconds:.1f}s", (0, 165, 255)
    else:
        text, color = "Eyes: OPEN", (0, 200, 0)
    cv2.putText(frame, text, (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # 3) EAR 막대: 0 ~ 0.4 범위를 길이 200픽셀로 나타내고, 기준값 위치에 빨간 선을 긋는다
    #    막대가 빨간 선 왼쪽으로 줄어들면 '감음'으로 판단된다.
    x0, y0, bar_w, bar_h, max_ear = 10, 152, 200, 12, 0.4
    filled = int(min(state.ear / max_ear, 1.0) * bar_w)
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (80, 80, 80), -1)  # 회색 바탕
    cv2.rectangle(frame, (x0, y0), (x0 + filled, y0 + bar_h), color, -1)  # 현재 EAR
    tx = x0 + int(min(ear_threshold / max_ear, 1.0) * bar_w)
    cv2.line(frame, (tx, y0 - 3), (tx, y0 + bar_h + 3), (0, 0, 255), 2)  # 기준값
    # 고개를 숙여 엄격한 기준값을 쓰는 중이면 'head down'이라고 함께 쓴다
    label = f"th={ear_threshold:.2f}" + (" (head down: strict)" if state.head_down else "")
    cv2.putText(frame, label, (x0 + bar_w + 8, y0 + 11),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def draw_direction(frame, state, face_landmarks):
    """3단계: 고개 각도, 시선, 화면을 보는지 표시하고 코에서 고개 방향 화살표를 그린다."""
    h, w = frame.shape[:2]

    # 1) 고개 방향 화살표 (파란색): 코끝에서 고개가 향하는 쪽으로
    #    각도가 클수록 화살표가 길어진다. (화면 y는 아래가 +라서 pitch에 - 를 붙인다)
    nose = face_landmarks[1]
    x0, y0 = int(nose.x * w), int(nose.y * h)
    length = 150
    dx = math.sin(math.radians(state.head_yaw)) * length
    dy = -math.sin(math.radians(state.head_pitch)) * length
    cv2.arrowedLine(frame, (x0, y0), (int(x0 + dx), int(y0 + dy)), (255, 128, 0), 3, tipLength=0.25)

    # 2) 숫자 표시
    cv2.putText(frame, f"Head: yaw {state.head_yaw:+.0f}  pitch {state.head_pitch:+.0f}  roll {state.head_roll:+.0f}",
                (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 100), 2)
    eyes = "" if state.eyes_used else "  (eyes closed: head only)"
    cv2.putText(frame, f"Gaze: yaw {state.gaze_yaw:+.0f}  pitch {state.gaze_pitch:+.0f}{eyes}",
                (10, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    # 3) 화면을 보는지: SCREEN(초록) / AWAY + 방향(주황)
    if state.looking_at_screen:
        text, color = "Looking: SCREEN", (0, 200, 0)
    else:
        text, color = f"Looking: AWAY ({state.direction})", (0, 165, 255)
    cv2.putText(frame, text, (10, 242), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)


def draw_calibration(frame, seconds_left):
    """보정 중이면 안내 문구 (노란색)."""
    if seconds_left > 0:
        cv2.putText(frame, f"Calibrating... look at screen center, eyes open {seconds_left:.1f}s",
                    (10, 272), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)


def draw_drowsy_warning(frame):
    """졸음 경고: 화면 테두리를 빨갛게 하고 가운데에 큰 글씨를 띄운다.

    (OpenCV 기본 글꼴은 한글을 못 써서 'DROWSY'(졸음)라고 영어로 표시한다)
    """
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)  # 빨간 테두리

    text = "DROWSY! Wake up!"
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = (w - tw) // 2, h // 2
    # 글씨가 잘 보이도록 뒤에 빨간 상자를 깔고 흰 글씨를 쓴다
    cv2.rectangle(frame, (x - 20, y - th - 20), (x + tw + 20, y + 20), (0, 0, 200), -1)
    cv2.putText(frame, text, (x, y), font, scale, (255, 255, 255), thick)


def _mmss(seconds):
    """초를 '분:초' 글자로 바꾼다. 예) 75 → '1:15'"""
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def draw_presence(frame, state):
    """4단계: 자리 상태를 오른쪽 위에, 이탈 중이면 화면 가운데에 크게 표시한다.

    이탈 중이면 화면 전체를 어둡게 하므로, 다른 그리기보다 '먼저' 불러야 한다.
    """
    h, w = frame.shape[:2]

    # 1) 자리 이탈 중이면: 화면을 어둡게 하고 가운데에 크게 표시
    if state.status == "AWAY":
        frame[:] = (frame * 0.4).astype(frame.dtype)  # 40% 밝기로 어둡게
        text = f"AWAY FROM SEAT  {_mmss(state.missing_seconds)}"
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        cv2.putText(frame, text, ((w - tw) // 2, h // 2), font, scale, (0, 0, 255), thick)

    # 2) 오른쪽 위: 자리 상태 + 이번 실행의 이탈 횟수·총 시간
    if state.status == "PRESENT":
        text, color = "Seat: PRESENT", (0, 200, 0)  # 초록
    elif state.status == "CHECKING":
        text, color = f"Seat: CHECKING {state.missing_seconds:.1f}s", (0, 255, 255)  # 노랑
    else:
        text, color = f"Seat: AWAY {_mmss(state.missing_seconds)}", (0, 0, 255)  # 빨강
    lines = [(text, color, 0.7, 2),
             (f"Left seat: {state.away_count} times, total {_mmss(state.total_away_seconds)}",
              (255, 255, 255), 0.5, 1)]
    y = 30
    for line, col, scale, thick in lines:
        (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(frame, line, (w - tw - 10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick)
        y += 25


def draw_focus(frame, state):
    """5단계: 집중도 점수를 오른쪽에 크게, 막대와 함께 표시한다."""
    h, w = frame.shape[:2]
    colors = {"GOOD": (0, 200, 0), "OK": (0, 255, 255), "LOW": (0, 0, 255), "-": (200, 200, 200)}
    color = colors[state.level]

    def right_text(text, y, scale, col, thick):  # 오른쪽 끝에 맞춰 글자 쓰기
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        cv2.putText(frame, text, (w - tw - 10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick)

    # 1) 점수 (크게)
    score_text = "--" if state.score is None else f"{state.score:.0f}"
    right_text(f"Focus {score_text} ({state.level})", 100, 1.0, color, 3)

    # 2) 점수 막대: 0~100을 길이 200픽셀로
    bar_w, bar_h = 200, 12
    x0, y0 = w - bar_w - 10, 112
    filled = 0 if state.score is None else int(state.score / 100 * bar_w)
    cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + bar_h), (80, 80, 80), -1)
    cv2.rectangle(frame, (x0, y0), (x0 + filled, y0 + bar_h), color, -1)

    # 3) 지금 상태와 이번 실행 평균
    right_text(f"Now: {state.state}", 148, 0.55, (255, 255, 255), 2)
    avg = "--" if state.session_average is None else f"{state.session_average:.0f}"
    right_text(f"Session avg: {avg}", 172, 0.5, (255, 255, 255), 1)


def draw_graph(frame, history, graph_seconds, good, low):
    """6단계: 화면 아래에 최근 집중도 꺾은선 그래프를 그린다.

    history: [(경과 시간 초, 점수), ...]  (세션 기록에서 1초마다 쌓인 값)
    """
    h, w = frame.shape[:2]
    panel_h = 90
    top = h - panel_h
    left, right = 40, w - 10

    # 1) 반투명 어두운 바탕
    panel = frame[top:h, :]
    panel[:] = (panel * 0.35).astype(frame.dtype)

    def y_of(score):  # 점수(0~100) → 화면 y 좌표 (위가 100점)
        return int(top + 8 + (100 - score) / 100 * (panel_h - 22))

    # 2) 기준선: GOOD(초록), LOW(빨강) 점선 느낌의 얇은 선
    for value, color in ((good, (0, 150, 0)), (low, (0, 0, 180))):
        cv2.line(frame, (left, y_of(value)), (right, y_of(value)), color, 1)
        cv2.putText(frame, str(value), (5, y_of(value) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    cv2.putText(frame, f"Focus (last {graph_seconds // 60} min)", (left, h - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    if not history:
        return
    # 3) 최근 graph_seconds초 기록만 꺾은선으로. 가장 최근이 오른쪽 끝
    latest = history[-1][0]
    points = []
    for t, score in history:
        if t < latest - graph_seconds:
            continue
        x = int(right - (latest - t) / graph_seconds * (right - left))
        points.append((x, y_of(score)))
    if len(points) >= 2:
        cv2.polylines(frame, [np.array(points, dtype=np.int32)], False, (255, 255, 255), 2)


def draw_alert(frame, message):
    """6단계: 알림 문구를 화면 위쪽 가운데에 노란 상자로 띄운다."""
    if not message:
        return
    h, w = frame.shape[:2]
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
    (tw, th), _ = cv2.getTextSize(message, font, scale, thick)
    x, y = (w - tw) // 2, int(h * 0.3)
    cv2.rectangle(frame, (x - 15, y - th - 15), (x + tw + 15, y + 15), (0, 200, 255), -1)
    cv2.putText(frame, message, (x, y), font, scale, (0, 0, 0), thick)


def draw_experiment(frame, status):
    """평가 실험 안내: 지금 할 일, 남은 시간, 다음 할 일을 화면 아래쪽에 크게 보여 준다."""
    h, w = frame.shape[:2]
    top, bottom = h - 172, h - 115
    box = frame[top:bottom, :]
    box[:] = (box * 0.3).astype(frame.dtype)  # 글씨가 잘 보이게 어둡게
    if not status.started:
        line1, line2, color = "EXPERIMENT MODE", "Press c to calibrate, then press e to start", (0, 255, 255)
    elif status.finished:
        line1, line2, color = "EXPERIMENT FINISHED", "Press q to quit (results are saved)", (0, 255, 0)
    else:
        sec = int(status.seconds_left) + 1
        line1 = f"[{status.segment}/{status.total}] NOW: {status.instruction_en}  {sec // 60}:{sec % 60:02d}"
        line2, color = f"NEXT: {status.next_en}", (0, 255, 255)
    cv2.putText(frame, line1, (10, top + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
    cv2.putText(frame, line2, (10, top + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)


def draw_status(frame, face_found: bool, fps: float, sound_on: bool = True):
    """왼쪽 위에 얼굴 인식 여부와 FPS(초당 처리 프레임 수)를 쓴다.

    OpenCV 기본 글꼴은 한글을 못 그리므로 화면 글자는 영어로 쓴다.
    """
    if face_found:
        text, color = "Face: OK", (0, 200, 0)  # 초록색 (BGR 순서)
    else:
        text, color = "Face: NOT FOUND", (0, 0, 255)  # 빨간색
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    # 키 안내: 오른쪽의 집중도 글자와 겹치지 않도록 아래쪽(그래프 바로 위)에 쓴다
    h = frame.shape[0]
    sound = "ON" if sound_on else "OFF"
    cv2.putText(frame, f"q: quit   c: calibrate (look at screen)   m: sound {sound}", (10, h - 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
