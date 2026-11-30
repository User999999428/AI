"""얼굴 방향, 시선 방향 추정 모듈 (3단계).

[1] 얼굴 방향 (고개 각도)
  MediaPipe는 '기준 얼굴 모형'을 지금 얼굴 위치로 옮기는 4×4 행렬(변환 행렬)을 준다.
  이 행렬로 '얼굴이 정면으로 향하는 방향(코가 가리키는 방향)'을 3차원 화살표로 구한다.
  그 화살표가 '얼굴 → 카메라' 방향과 몇 도 어긋났는지가 고개 각도다.
    - yaw   (좌우 돌림) : + 화면 오른쪽 / - 화면 왼쪽
    - pitch (위아래 끄덕임): + 위 / - 아래
    - roll  (옆으로 갸웃): + 시계 방향(정수리가 화면 오른쪽으로)

[2] 눈동자 방향
  눈꼬리 두 점을 잇는 선 위에서 눈동자(홍채 중심)가 어디쯤 있는지 비율로 잰다.
    좌우 비율: 0 = 화면 왼쪽 눈꼬리, 0.5 = 가운데, 1 = 화면 오른쪽 눈꼬리
    위아래 비율: 눈꼬리 선에서 위(-)/아래(+)로 얼마나 떨어졌는지 (눈 너비 기준)
  비율을 각도로 바꾼다 (config.EYE_DEG_PER_RATIO).

[3] 시선 = 고개 각도 + 눈동자 각도
  고개를 오른쪽으로 돌려도 눈동자를 왼쪽으로 돌리면 여전히 화면을 볼 수 있다.
  그래서 둘을 더한 값으로 '화면을 보고 있는지' 판단한다.

자세한 설명(보고서용): docs/stage3_head_gaze.md

※ 화면은 좌우 반전(거울)된 상태로 분석하므로, '화면 오른쪽' = 사용자 자신의 오른쪽이다.
"""

import math
import statistics
from dataclasses import dataclass

import numpy as np

# 눈동자(홍채 중심) 번호와 그 눈의 양 끝 번호 (화면 기준)
#   (눈동자, 화면 왼쪽 끝, 화면 오른쪽 끝)
SCREEN_LEFT_IRIS = (468, 33, 133)
SCREEN_RIGHT_IRIS = (473, 362, 263)
NOSE_TIP = 1


# ── 1. 고개 각도 ────────────────────────────────────────────

def head_angles(matrix):
    """변환 행렬(4×4)에서 고개 각도 (yaw, pitch, roll)을 '도' 단위로 구한다.

    좌표 방향: x = 화면 오른쪽, y = 위, z = 카메라 쪽 (사진 실험으로 확인함)
    """
    m = np.array(matrix)
    rotation = m[:3, :3]  # 회전 부분
    rotation = rotation / np.linalg.norm(rotation[:, 0])  # 크기 정보를 빼고 '방향'만 남긴다
    position = m[:3, 3]  # 얼굴이 카메라 기준으로 어디 있는지

    forward = rotation @ np.array([0.0, 0.0, 1.0])  # 얼굴이 향하는 방향 (코 방향)
    up = rotation @ np.array([0.0, 1.0, 0.0])  # 정수리 방향
    to_camera = -position / np.linalg.norm(position)  # 얼굴에서 카메라를 향하는 방향

    def yaw_of(v):  # 화살표가 좌우로 몇 도 기울었나
        return math.degrees(math.atan2(v[0], v[2]))

    def pitch_of(v):  # 화살표가 위아래로 몇 도 기울었나
        return math.degrees(math.atan2(v[1], math.hypot(v[0], v[2])))

    # '얼굴 방향'과 '카메라 쪽 방향'의 차이 = 카메라를 기준으로 고개를 얼마나 돌렸나
    # (얼굴이 화면 위쪽에 찍히면, 카메라를 볼 때도 얼굴은 아래를 향한다. 그 차이를 빼 주는 것)
    yaw = yaw_of(forward) - yaw_of(to_camera)
    pitch = pitch_of(forward) - pitch_of(to_camera)
    roll = math.degrees(math.atan2(up[0], up[1]))
    return yaw, pitch, roll


# ── 2. 눈동자 위치 ──────────────────────────────────────────

def iris_ratios(face_landmarks, width, height):
    """두 눈의 눈동자 위치 비율 (좌우, 위아래)을 평균해서 돌려준다.

    좌우: 0.5가 가운데, 클수록 화면 오른쪽
    위아래: 0 근처가 가운데, +면 아래, -면 위 (눈 너비를 1로 본 거리)
    """
    def point(i):  # 픽셀 좌표로 바꾼다 (비율 그대로 재면 가로세로가 왜곡됨)
        return np.array([face_landmarks[i].x * width, face_landmarks[i].y * height])

    horizontals, verticals = [], []
    for iris, left, right in (SCREEN_LEFT_IRIS, SCREEN_RIGHT_IRIS):
        a, b, c = point(left), point(right), point(iris)
        eye = b - a  # 눈꼬리 → 눈꼬리 화살표
        length2 = eye @ eye
        if length2 == 0:
            continue
        rel = c - a
        # 눈꼬리 선 '방향'으로 얼마나 갔나 → 좌우 비율 (고개를 갸웃해도 정확하게)
        horizontals.append((rel @ eye) / length2)
        # 눈꼬리 선에서 '수직'으로 얼마나 떨어졌나 → 위아래 (화면 y는 아래가 +)
        verticals.append((eye[0] * rel[1] - eye[1] * rel[0]) / length2)
    if not horizontals:
        return 0.5, 0.0
    return sum(horizontals) / len(horizontals), sum(verticals) / len(verticals)


# ── 3. 매 프레임 판단 ───────────────────────────────────────

@dataclass
class DirectionState:
    """한 프레임의 방향 분석 결과 (숫자 데이터만 담는다)."""

    head_yaw: float  # 고개 좌우 (도, 보정 기준)
    head_pitch: float  # 고개 위아래 (도, 보정 기준)
    head_roll: float  # 고개 갸웃 (도) - 표시만 하고 판단에는 안 씀
    gaze_yaw: float  # 시선 좌우 = 고개 + 눈동자 (도)
    gaze_pitch: float  # 시선 위아래 = 고개 + 눈동자 (도)
    eyes_used: bool  # 눈동자도 썼는가 (눈을 감았으면 눈동자를 믿을 수 없어 고개만 씀)
    direction: str  # "CENTER", "LEFT", "DOWN", "DOWN RIGHT" 같은 시선 방향 이름
    looking_at_screen: bool  # 화면을 보고 있는가
    head_down: bool  # 고개를 숙였는가 (책 보는 중일 수 있음 → 눈 감김을 더 엄격하게 판단)
    calibration_left: float  # 보정 중이면 남은 시간(초)


class DirectionEstimator:
    """프레임마다 고개 각도와 시선을 계산하고, 화면을 보는지 판단한다."""

    def __init__(self, yaw_limit, pitch_limit, head_down_deg, eye_deg_per_ratio,
                 gaze_v_center=-0.06, smoothing=0.5, calibration_seconds=3.0):
        self.yaw_limit = yaw_limit
        self.pitch_limit = pitch_limit
        self.head_down_deg = head_down_deg
        self.eye_deg_per_ratio = eye_deg_per_ratio
        self.smoothing = smoothing
        self.calibration_seconds = calibration_seconds
        # '정면'의 기준값. 보정(c 키)하면 화면을 볼 때의 값으로 바뀐다.
        self.neutral = {"yaw": 0.0, "pitch": 0.0, "iris_h": 0.5, "iris_v": gaze_v_center}
        self._smoothed = None  # 흔들림을 줄인 측정값들
        self._calib_end = None
        self._calib_samples = []
        self.calibration_done = False  # 보정이 막 끝난 프레임에만 True

    # ── 보정: '화면을 보는 방향'을 0으로 맞추기 ───────────────

    def start_calibration(self, now):
        self._calib_end = now + self.calibration_seconds
        self._calib_samples = []

    def _finish_calibration(self):
        self._calib_end = None
        if not self._calib_samples:
            return False
        # 가운데 값(중앙값): 보정 중 잠깐 딴 데를 봐도 거의 영향을 받지 않는다
        for key in self.neutral:
            self.neutral[key] = statistics.median(s[key] for s in self._calib_samples)
        return True

    # ── 매 프레임 분석 ────────────────────────────────────────

    def _smooth(self, raw):
        """이전 값과 새 값을 섞어서 흔들림을 줄인다."""
        if self._smoothed is None:
            self._smoothed = dict(raw)
        else:
            a = self.smoothing
            for key, value in raw.items():
                self._smoothed[key] = a * value + (1 - a) * self._smoothed[key]
        return self._smoothed

    def update(self, matrix, face_landmarks, width, height, now, eyes_closed=False):
        """얼굴 한 개를 분석해 DirectionState를 돌려준다.

        eyes_closed: 눈을 감았으면 True. 이때 눈동자 위치는 믿을 수 없어서 고개 각도만 쓴다.
        """
        yaw, pitch, roll = head_angles(matrix)
        iris_h, iris_v = iris_ratios(face_landmarks, width, height)
        s = self._smooth({"yaw": yaw, "pitch": pitch, "roll": roll, "iris_h": iris_h, "iris_v": iris_v})

        # 보정 중이면 값을 모은다
        self.calibration_done = False
        calibration_left = 0.0
        if self._calib_end is not None:
            if not eyes_closed:  # 눈 감은 순간(깜빡임)은 눈동자 값이 엉터리라 빼고 모은다
                self._calib_samples.append({"yaw": yaw, "pitch": pitch, "iris_h": iris_h, "iris_v": iris_v})
            if now >= self._calib_end:
                self.calibration_done = self._finish_calibration()
            else:
                calibration_left = self._calib_end - now

        # 기준(정면)에서 얼마나 벗어났나
        n = self.neutral
        head_yaw = s["yaw"] - n["yaw"]
        head_pitch = s["pitch"] - n["pitch"]

        # 눈동자 각도: 비율이 기준에서 벗어난 만큼 × 변환 비율
        #   위아래는 화면 좌표(아래가 +)와 각도(위가 +)의 방향이 반대라서 - 를 붙인다
        eyes_used = not eyes_closed
        eye_yaw = (s["iris_h"] - n["iris_h"]) * self.eye_deg_per_ratio if eyes_used else 0.0
        eye_pitch = -(s["iris_v"] - n["iris_v"]) * self.eye_deg_per_ratio if eyes_used else 0.0

        # 시선 = 고개 + 눈동자
        gaze_yaw = head_yaw + eye_yaw
        gaze_pitch = head_pitch + eye_pitch

        # 시선 방향 이름 붙이기
        parts = []
        if gaze_pitch > self.pitch_limit:
            parts.append("UP")
        elif gaze_pitch < -self.pitch_limit:
            parts.append("DOWN")
        if gaze_yaw > self.yaw_limit:
            parts.append("RIGHT")
        elif gaze_yaw < -self.yaw_limit:
            parts.append("LEFT")
        direction = " ".join(parts) if parts else "CENTER"

        return DirectionState(
            head_yaw=head_yaw,
            head_pitch=head_pitch,
            head_roll=s["roll"],
            gaze_yaw=gaze_yaw,
            gaze_pitch=gaze_pitch,
            eyes_used=eyes_used,
            direction=direction,
            looking_at_screen=(direction == "CENTER"),
            # 고개 숙임은 '고개 각도'만 본다. (눈동자만 내려도 눈꺼풀이 내려오지만,
            #  눈을 감으면 눈동자 위치를 믿을 수 없어서 졸음과 구분이 안 되기 때문)
            head_down=head_pitch < -self.head_down_deg,
            calibration_left=calibration_left,
        )

    def reset(self):
        """얼굴이 안 보일 때 호출한다. 흔들림 줄이기 기록을 지운다."""
        self._smoothed = None
