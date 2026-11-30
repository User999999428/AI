"""집중 상태 판단 평가 실험의 시간표 안내 (5단계 검증용).

정해진 시간표대로 화면 보기, 책 보기, 휴대폰 보기, 눈 감기, 자리 비우기를 하면서,
프로그램이 매 순간 내린 판단(5단계 상태)과 '시간표(정답)'를 비교한다.

이 모듈은 '지금 시간표상 무엇을 해야 하는지'만 알려 준다.
프로그램의 판단(2~5단계)에는 전혀 쓰이지 않는다. (정답을 보고 판단하면 공정한 실험이 아니므로)
"""

import csv
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SCHEDULE = Path(__file__).resolve().parent.parent / "experiments" / "schedule_10min.csv"

# 활동 → 프로그램이 내야 할 정답 상태 (5단계 상태 이름)
ACTIVITY_TRUTH = {
    "screen": "FOCUSED",        # 화면 보기 → 집중
    "book": "READING",          # 책 보기 → 책 읽기
    "phone": "DISTRACTED",      # 휴대폰 보기 → 딴짓 (공부가 아님)
    "eyes_closed": "DROWSY",    # 눈 감기 → 졸음
    "away": "AWAY",             # 자리 비우기 → 자리 이탈
}


def load_schedule(path=DEFAULT_SCHEDULE):
    """시간표 CSV를 읽는다. 각 줄: activity, seconds, instruction_en, instruction_ko"""
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    segments = []
    for r in rows:
        if r["activity"] not in ACTIVITY_TRUTH:
            raise ValueError(f"시간표에 모르는 활동이 있습니다: {r['activity']} (가능: {', '.join(ACTIVITY_TRUTH)})")
        segments.append({"activity": r["activity"], "seconds": float(r["seconds"]),
                         "en": r["instruction_en"], "ko": r["instruction_ko"]})
    return segments


@dataclass
class ExperimentStatus:
    """지금 실험이 어디까지 왔는지."""

    started: bool  # e 키로 시작했나
    running: bool  # 시간표 진행 중인가
    finished: bool  # 시간표가 끝났나
    segment: int  # 몇 번째 활동인지 (1부터)
    total: int  # 활동 개수
    activity: str  # 활동 이름 (screen, book, ...)
    instruction_en: str  # 화면에 보여 줄 안내 (영어)
    instruction_ko: str  # 콘솔에 보여 줄 안내 (한국어)
    t: float  # 실험 시작 후 지난 시간 (초)
    t_in_segment: float  # 이 활동을 시작한 뒤 지난 시간 (초)
    seconds_left: float  # 이 활동이 끝날 때까지 남은 시간 (초)
    next_en: str  # 다음 활동 안내 (영어)
    changed: bool  # 이번 프레임에 활동이 바뀌었나 (소리로 알리기용)


class ExperimentGuide:
    def __init__(self, segments):
        self.segments = segments
        self.total_seconds = sum(s["seconds"] for s in segments)
        self._start = None
        self._last_segment = 0

    def start(self, now):
        self._start = now
        self._last_segment = 0

    def status(self, now):
        n = len(self.segments)
        if self._start is None:
            return ExperimentStatus(False, False, False, 0, n, "", "", "", 0.0, 0.0, 0.0, self.segments[0]["en"], False)
        t = now - self._start
        if t >= self.total_seconds:
            changed = self._last_segment != n + 1
            self._last_segment = n + 1
            return ExperimentStatus(True, False, True, n, n, "", "", "", t, 0.0, 0.0, "", changed)
        # 지금 몇 번째 활동인지 찾기
        begin = 0.0
        for i, seg in enumerate(self.segments, 1):
            if t < begin + seg["seconds"]:
                break
            begin += seg["seconds"]
        changed = i != self._last_segment
        self._last_segment = i
        nxt = self.segments[i]["en"] if i < n else "Finish"
        return ExperimentStatus(True, True, False, i, n, seg["activity"], seg["en"], seg["ko"],
                                t, t - begin, begin + seg["seconds"] - t, nxt, changed)
