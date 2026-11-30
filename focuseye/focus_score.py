"""집중도 점수 계산 모듈 (5단계).

[원리]
1) 매 순간(프레임)의 상태를 하나로 정한다. (앞에서부터 먼저 맞는 것)
       자리 이탈(4단계)                         → AWAY        0점
       얼굴이 잠깐 안 보임(4단계 CHECKING)      → 판단 보류 (점수 계산에서 뺌)
       졸음(2단계)                              → DROWSY      0점
       고개 숙임(3단계, 졸음 아님)               → READING     0.8점 (책·공책)
       시선이 화면 밖으로 2초 넘게(3단계)        → DISTRACTED  0점
       그 밖 (화면을 봄)                        → FOCUSED     1점
   (짧은 눈 깜빡임, 2초 이내로 잠깐 딴 데 보기는 FOCUSED로 본다)

2) 최근 60초 동안 상태 점수의 '시간 평균' × 100 = 집중도 (0 ~ 100)
       예) 최근 60초 중 45초 FOCUSED, 15초 AWAY → (45×1 + 15×0) ÷ 60 × 100 = 75점

자세한 설명(보고서용): docs/stage5_focus_score.md
"""

from collections import deque
from dataclasses import dataclass

FOCUSED = "FOCUSED"
READING = "READING"
DISTRACTED = "DISTRACTED"
DROWSY = "DROWSY"
AWAY = "AWAY"
UNKNOWN = "UNKNOWN"  # 판단 보류 (얼굴이 잠깐 안 보임)


@dataclass
class FocusState:
    """한 프레임의 집중도 결과 (숫자 데이터만 담는다)."""

    state: str  # 지금 상태 (FOCUSED, READING, ...)
    score: float  # 최근 집중도 0~100 (아직 데이터가 없으면 None)
    level: str  # GOOD / OK / LOW (score가 None이면 "-")
    session_average: float  # 이번 실행 전체의 평균 집중도 0~100 (데이터가 없으면 None)


class FocusScorer:
    """2·3·4단계 결과를 합쳐 집중도 점수를 계산한다."""

    def __init__(self, weights, window_seconds=60, look_away_grace=2.0, good=70, low=40):
        self.weights = weights
        self.window_seconds = window_seconds
        self.look_away_grace = look_away_grace
        self.good = good
        self.low = low
        self._history = deque()  # 최근 기록: (시각, 걸린 시간, 상태 점수)
        self._last_now = None
        self._look_away_since = None  # 시선이 화면 밖으로 나간 시각
        self._session_sum = 0.0  # 이번 실행 전체: (상태 점수 × 시간)의 합
        self._session_time = 0.0  # 이번 실행 전체: 판단한 시간의 합

    def classify(self, presence, eye_state, direction, now):
        """지금 상태를 하나로 정한다. (위에서부터 먼저 맞는 것)"""
        if presence.status == "AWAY" or eye_state is None or direction is None or eye_state.is_drowsy:
            # 시선을 판단할 수 없는 상태 → '딴 곳 보기' 시간 기록도 지운다
            # (지우지 않으면, 돌아오자마자 예전 기록 때문에 DISTRACTED가 될 수 있다)
            self._look_away_since = None
            if presence.status == "AWAY":
                return AWAY
            if eye_state is None or direction is None:  # 얼굴이 잠깐 안 보임
                return UNKNOWN
            return DROWSY

        # 고개를 숙였고 졸음은 아님 → 책·공책을 보는 중일 수 있음
        #   (책을 읽다 눈을 깜빡여도 READING 그대로. 졸음은 위에서 이미 걸렀다)
        if direction.head_down:
            self._look_away_since = None
            return READING

        # 시선이 화면 밖에 나가 있던 시간 재기 (2단계 졸음, 4단계 이탈과 같은 방법)
        if direction.looking_at_screen:
            self._look_away_since = None
        elif self._look_away_since is None:
            self._look_away_since = now
        if self._look_away_since is not None and now - self._look_away_since > self.look_away_grace:
            return DISTRACTED
        return FOCUSED  # 화면을 봄 (짧은 깜빡임, 잠깐 딴 데 보기 포함)

    def update(self, presence, eye_state, direction, now):
        state = self.classify(presence, eye_state, direction, now)

        # 지난 프레임부터 지금까지 걸린 시간 (프레임이 빠르든 느리든 '시간'으로 공평하게 계산)
        #   프로그램이 잠깐 멈췄을 때 한 프레임이 너무 크게 계산되지 않도록 최대 1초로 자른다.
        dt = 0.0 if self._last_now is None else min(now - self._last_now, 1.0)
        self._last_now = now

        if state != UNKNOWN and dt > 0:
            value = self.weights[state]
            self._history.append((now, dt, value))
            self._session_sum += value * dt
            self._session_time += dt

        # 오래된 기록 버리기: 최근 window_seconds 초만 남긴다
        while self._history and self._history[0][0] < now - self.window_seconds:
            self._history.popleft()

        # 최근 집중도 = (상태 점수 × 시간)의 합 ÷ 시간의 합 × 100
        total_time = sum(dt for _, dt, _ in self._history)
        if total_time > 0:
            score = sum(v * dt for _, dt, v in self._history) / total_time * 100
        else:
            score = None

        if score is None:
            level = "-"
        elif score >= self.good:
            level = "GOOD"
        elif score < self.low:
            level = "LOW"
        else:
            level = "OK"

        session = self._session_sum / self._session_time * 100 if self._session_time > 0 else None
        return FocusState(state=state, score=score, level=level, session_average=session)
