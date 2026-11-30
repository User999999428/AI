"""세션 기록 모듈 (6단계).

프로그램을 켠 동안(한 '세션')의 집중도를 '숫자로만' 기록한다. 사진·영상은 절대 저장하지 않는다.

[만드는 파일] sessions/ 폴더
1) session_2026-11-30_14-30-05.csv  : 1초마다 한 줄 (시각, 점수, 상태, EAR, 시선 각도 ...)
2) summary.csv                      : 세션이 끝날 때마다 한 줄 (시작·끝, 평균 점수, 상태별 시간 ...)

CSV는 엑셀로 열 수 있고, tools/plot_session.py 로 그래프를 그릴 수 있다.
"""

import csv
from datetime import datetime
from pathlib import Path

STATES = ["FOCUSED", "READING", "DISTRACTED", "DROWSY", "AWAY", "UNKNOWN"]

# exp_로 시작하는 열: 평가 실험 중일 때만 채운다 (시간표상 지금 해야 할 활동 = 정답). 평소에는 빈칸
DETAIL_FIELDS = ["time", "elapsed_s", "score", "state", "present", "ear", "gaze_yaw", "gaze_pitch", "head_pitch",
                 "exp_segment", "exp_t", "exp_activity"]
SUMMARY_FIELDS = (["start", "end", "minutes", "average_score"]
                  + [f"{s.lower()}_min" for s in STATES]
                  + ["away_count", "drowsy_count", "low_alerts"])


def _num(value, digits=3):
    """숫자를 반올림한다. 값이 없으면(None) 빈칸."""
    return "" if value is None else round(value, digits)


class SessionRecorder:
    """매 프레임 결과를 받아 1초마다 CSV에 한 줄씩 저장하고, 그래프용 기록도 메모리에 가지고 있다."""

    def __init__(self, folder, interval=1.0, start=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.start_time = start or datetime.now()
        self.path = self.folder / f"session_{self.start_time:%Y-%m-%d_%H-%M-%S}.csv"
        # utf-8-sig: 엑셀에서 열어도 글자가 깨지지 않게
        self._file = open(self.path, "w", newline="", encoding="utf-8-sig")
        self._writer = csv.DictWriter(self._file, fieldnames=DETAIL_FIELDS)
        self._writer.writeheader()
        self.history = []  # 그래프용: (경과 시간 초, 점수) 목록
        self.state_seconds = {s: 0.0 for s in STATES}  # 상태별로 머문 시간
        self.drowsy_count = 0  # 졸음이 시작된 횟수
        self._first_now = None
        self._last_now = None
        self._next_write = None
        self._last_state = None
        self._last_focus = None
        self.closed = False

    def update(self, now, focus, presence, eye_state, direction, experiment=None):
        """매 프레임 호출한다. now: time.monotonic() 값.

        experiment: 평가 실험 중이면 ExperimentStatus (시간표 정보를 함께 기록). 아니면 None.
        """
        if self._first_now is None:
            self._first_now = now
            self._next_write = now
        # 상태별 시간 더하기 (프로그램이 잠깐 멈춘 경우를 대비해 최대 1초)
        if self._last_now is not None:
            self.state_seconds[focus.state] += min(now - self._last_now, 1.0)
        self._last_now = now
        if focus.state == "DROWSY" and self._last_state != "DROWSY":
            self.drowsy_count += 1
        self._last_state = focus.state
        self._last_focus = focus

        # interval초마다 한 줄 저장
        if now >= self._next_write:
            self._next_write += self.interval
            if self._next_write <= now:  # 프로그램이 오래 멈췄으면 다음 저장 시각을 지금 기준으로
                self._next_write = now + self.interval
            elapsed = now - self._first_now
            self._writer.writerow({
                "time": datetime.now().strftime("%H:%M:%S"),
                "elapsed_s": round(elapsed, 1),
                "score": _num(focus.score, 1),
                "state": focus.state,
                "present": 0 if presence.status == "AWAY" else 1,
                "ear": _num(eye_state.ear if eye_state else None),
                "gaze_yaw": _num(direction.gaze_yaw if direction else None, 1),
                "gaze_pitch": _num(direction.gaze_pitch if direction else None, 1),
                "head_pitch": _num(direction.head_pitch if direction else None, 1),
                "exp_segment": experiment.segment if experiment else "",
                "exp_t": round(experiment.t, 1) if experiment else "",
                "exp_activity": experiment.activity if experiment else "",
            })
            self._file.flush()  # 바로 파일에 쓴다 (프로그램이 갑자기 꺼져도 기록이 남게)
            if focus.score is not None:
                self.history.append((elapsed, focus.score))

    def close(self, away_count=0, low_alerts=0):
        """세션을 끝내고 summary.csv에 한 줄 추가한다. 요약(dict)을 돌려준다."""
        if self.closed:
            return None
        self.closed = True
        self._file.close()
        end = datetime.now()
        total = sum(self.state_seconds.values())
        average = None
        if self._last_focus is not None:
            average = self._last_focus.session_average
        summary = {
            "start": f"{self.start_time:%Y-%m-%d %H:%M:%S}",
            "end": f"{end:%Y-%m-%d %H:%M:%S}",
            "minutes": round(total / 60, 2),
            "average_score": _num(average, 1),
            **{f"{s.lower()}_min": round(self.state_seconds[s] / 60, 2) for s in STATES},
            "away_count": away_count,
            "drowsy_count": self.drowsy_count,
            "low_alerts": low_alerts,
        }
        summary_path = self.folder / "summary.csv"
        is_new = not summary_path.exists()
        # 엑셀용 표시(BOM)는 파일 맨 앞에 한 번만 있어야 해서, 새 파일일 때만 utf-8-sig로 쓴다
        encoding = "utf-8-sig" if is_new else "utf-8"
        with open(summary_path, "a", newline="", encoding=encoding) as f:
            writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
            if is_new:
                writer.writeheader()
            writer.writerow(summary)
        return summary
