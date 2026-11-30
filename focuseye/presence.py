"""자리 이탈 감지 모듈 (4단계).

[원리]
얼굴이 화면에 보이는지(1단계 결과)를 '시간'과 함께 본다.

    얼굴 보임 ─────────▶ PRESENT  (자리에 있음)
    얼굴 안 보임 (짧게) ─▶ CHECKING (잠깐 안 보임. 아직 이탈로 세지 않음)
    얼굴 안 보임 (오래) ─▶ AWAY     (자리 이탈! AWAY_SECONDS 이상 계속 안 보임)

얼굴이 다시 보이면 바로 PRESENT로 돌아온다.
이탈한 시간은 '얼굴이 처음 사라진 순간'부터 센다. (그때 이미 자리를 떠난 것이므로)

자세한 설명(보고서용): docs/stage4_presence.md
"""

from dataclasses import dataclass

PRESENT = "PRESENT"
CHECKING = "CHECKING"
AWAY = "AWAY"


@dataclass
class PresenceState:
    """한 프레임의 자리 상태 (숫자 데이터만 담는다)."""

    status: str  # PRESENT / CHECKING / AWAY
    missing_seconds: float  # 얼굴이 계속 안 보인 시간 (보이면 0)
    away_count: int  # 이번 실행에서 자리를 떠난 횟수
    total_away_seconds: float  # 이번 실행에서 자리를 비운 총 시간 (지금 비운 시간 포함)
    just_left: bool  # 이번 프레임에 '자리 이탈'로 바뀌었나
    just_returned: bool  # 이번 프레임에 자리 이탈에서 돌아왔나
    last_away_seconds: float  # 돌아왔을 때, 방금 비운 시간 (just_returned일 때만 의미 있음)


class PresenceDetector:
    """프레임마다 얼굴이 보이는지 받아서 자리 이탈을 판단한다."""

    def __init__(self, away_seconds=5.0):
        self.away_seconds = away_seconds
        self._missing_since = None  # 얼굴이 사라진 시각 (보이면 None)
        self._is_away = False  # 지금 자리 이탈 상태인가
        self.away_count = 0
        self._finished_away_seconds = 0.0  # 이미 돌아온 이탈들의 시간 합

    def update(self, face_found, now):
        """face_found: 이번 프레임에 얼굴이 보였나. now: 현재 시각(초)."""
        just_left = False
        just_returned = False
        last_away = 0.0

        if face_found:
            if self._is_away:
                # 자리 이탈에서 돌아옴 → 비운 시간을 합계에 더한다
                last_away = now - self._missing_since
                self._finished_away_seconds += last_away
                just_returned = True
            self._missing_since = None
            self._is_away = False
            missing = 0.0
        else:
            if self._missing_since is None:
                self._missing_since = now  # 방금 사라짐: 시각을 기억해 둔다
            missing = now - self._missing_since
            if missing >= self.away_seconds and not self._is_away:
                # 정해진 시간 넘게 안 보임 → 자리 이탈 확정
                self._is_away = True
                self.away_count += 1
                just_left = True

        if self._is_away:
            status = AWAY
        elif missing > 0:
            status = CHECKING
        else:
            status = PRESENT

        # 총 이탈 시간 = 이미 끝난 이탈들 + (지금 이탈 중이면) 지금 비운 시간
        total = self._finished_away_seconds + (missing if self._is_away else 0.0)

        return PresenceState(
            status=status,
            missing_seconds=missing,
            away_count=self.away_count,
            total_away_seconds=total,
            just_left=just_left,
            just_returned=just_returned,
            last_away_seconds=last_away,
        )
