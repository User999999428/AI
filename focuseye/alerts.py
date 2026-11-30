"""알림 모듈 (6단계).

[언제 알리나]
1) 졸음이 시작될 때 → 소리 (화면의 DROWSY 경고는 2단계에서 이미 띄운다)
2) 집중도가 LOW이면서, '지금도' 딴 곳을 보거나 졸고 있을 때 → 소리 + 화면 문구
   - 자리를 비웠다 막 돌아온 경우에도 최근 점수는 LOW일 수 있다.
     하지만 돌아와서 화면을 보는 사람에게 알림을 울리면 오히려 방해가 된다.
     그래서 '지금 상태'가 DISTRACTED(딴 곳 봄)나 DROWSY(졸음)일 때만 울린다.
   - 같은 알림이 계속 울리지 않도록, 한 번 울리면 정해진 시간 동안 쉰다.

[소리]
Windows는 시스템 알림음, Mac은 기본 효과음을 낸다.
소리를 낼 수 없는 환경이어도 프로그램이 멈추지 않게 했다.
"""

import subprocess
import sys
from pathlib import Path

MAC_SOUND = "/System/Library/Sounds/Glass.aiff"


def play_alert_sound():
    """알림음을 낸다. 프로그램이 멈추지 않도록 '기다리지 않고' 재생한다."""
    try:
        if sys.platform.startswith("win"):
            import winsound  # Windows에만 있는 기본 모듈

            # SND_ASYNC: 소리가 끝날 때까지 기다리지 않음 (영상이 멈추지 않게)
            winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)
        elif sys.platform == "darwin" and Path(MAC_SOUND).exists():
            subprocess.Popen(["afplay", MAC_SOUND])  # Popen: 기다리지 않고 실행
        else:
            print("\a", end="", flush=True)  # 그 밖: 터미널 '삑' 소리
    except Exception:
        pass  # 소리를 못 내도 분석은 계속한다


class AlertManager:
    """5단계 결과를 보고 알림을 울릴지 정한다."""

    def __init__(self, low_cooldown=60, drowsy_cooldown=10, show_seconds=4, sound=True):
        self.low_cooldown = low_cooldown
        self.drowsy_cooldown = drowsy_cooldown
        self.show_seconds = show_seconds
        self.sound = sound  # m 키로 켜고 끈다
        self.low_alert_count = 0  # 이번 실행에서 '집중도 낮음' 알림 횟수 (세션 기록용)
        self._last_low = None  # 마지막 '집중도 낮음' 알림 시각
        self._last_drowsy = None  # 마지막 졸음 알림 시각
        self._was_drowsy = False
        self._message = None  # 화면에 띄울 문구
        self._message_until = 0.0

    def _ring(self):
        if self.sound:
            play_alert_sound()

    def update(self, focus, now):
        """focus: 5단계 FocusState. 지금 화면에 띄울 알림 문구를 돌려준다 (없으면 None)."""
        # 1) 졸음이 '시작될 때' 한 번 소리
        is_drowsy = focus.state == "DROWSY"
        if is_drowsy and not self._was_drowsy:
            if self._last_drowsy is None or now - self._last_drowsy >= self.drowsy_cooldown:
                self._ring()
                self._last_drowsy = now
        self._was_drowsy = is_drowsy

        # 2) 집중도 낮음: 점수가 LOW이고, 지금도 집중하지 않는 중일 때만
        if focus.level == "LOW" and focus.state in ("DISTRACTED", "DROWSY"):
            if self._last_low is None or now - self._last_low >= self.low_cooldown:
                self._ring()
                self._last_low = now
                self.low_alert_count += 1
                self._message = "Focus is LOW - let's get back to it!"
                self._message_until = now + self.show_seconds

        if self._message is not None and now < self._message_until:
            return self._message
        return None
