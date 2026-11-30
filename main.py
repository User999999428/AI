"""FocusEye+ 실행 파일.

지금까지 만든 기능
- 1단계: 웹캠 화면 + 얼굴 랜드마크 표시
- 2단계: 눈 감김 감지 (EAR 계산, 오래 감으면 졸음 경고)
- 3단계: 얼굴 방향, 시선 방향 추정 (화면을 보는지 판단, 고개 숙임이면 눈 감김을 엄격하게 판단)
- 4단계: 자리 이탈 감지 (얼굴이 일정 시간 이상 안 보이면 자리 이탈, 횟수·총 시간 세기)
- 5단계: 집중도 점수 (2~4단계 결과를 합쳐 최근 60초의 집중도를 0~100점으로)
- 6단계: 그래프(화면 아래 최근 5분), 알림(소리·문구), 세션 기록(sessions/ 폴더에 숫자 CSV)

실행:  python main.py
       python main.py --ear-threshold 0.18 --drowsy-seconds 2   (기준값을 바꿔서 실행)
       python main.py --away-seconds 8                          (자리 이탈 판단 시간 바꾸기)
       python main.py --experiment                              (평가 실험 모드: 10분 시간표 안내)
키:    q = 종료
       c = 보정 (3초 동안 눈을 편하게 뜨고 화면 가운데 보기)
           → 눈 감김 기준값과 '화면을 보는 방향'을 내게 맞게 정한다
       m = 알림 소리 켜기/끄기
       e = 평가 실험 시작 (--experiment로 실행했을 때)

[개인정보 원칙]
웹캠 영상은 메모리에서 분석·표시만 하고, 파일로 절대 저장하지 않는다.
세션 기록(sessions/)에는 점수·상태·각도 같은 숫자만 저장한다.
"""

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

from focuseye import config
from focuseye.alerts import AlertManager, play_alert_sound
from focuseye.drawing import (
    draw_alert,
    draw_calibration,
    draw_direction,
    draw_drowsy_warning,
    draw_eye_points,
    draw_experiment,
    draw_eye_state,
    draw_face_landmarks,
    draw_focus,
    draw_graph,
    draw_presence,
    draw_status,
)
from focuseye.experiment import DEFAULT_SCHEDULE, ExperimentGuide, load_schedule
from focuseye.eye_state import SCREEN_LEFT_EYE, SCREEN_RIGHT_EYE, EyeStateDetector, eye_points
from focuseye.face_tracker import FaceTracker
from focuseye.focus_score import FocusScorer
from focuseye.head_gaze import DirectionEstimator
from focuseye.presence import PresenceDetector
from focuseye.session_log import SessionRecorder

WINDOW_NAME = "FocusEye+"


def main():
    """프로그램 본체. 정상 종료면 0, 오류면 1을 돌려준다.

    (run.bat은 이 값이 1이면 창을 바로 닫지 않고 오류 메시지를 보여 준다)
    """
    # 명령줄 옵션
    #   기준값의 기본값은 focuseye/config.py 에 있다. 옵션을 주면 이번 실행에서만 바뀐다.
    parser = argparse.ArgumentParser(description="FocusEye+")
    parser.add_argument("--camera", type=int, default=0, help="웹캠 번호 (기본 0)")
    parser.add_argument("--ear-threshold", type=float, default=config.EAR_THRESHOLD,
                        help=f"눈 감김 기준 EAR (기본 {config.EAR_THRESHOLD})")
    parser.add_argument("--drowsy-seconds", type=float, default=config.DROWSY_SECONDS,
                        help=f"졸음 판단 시간(초) (기본 {config.DROWSY_SECONDS})")
    parser.add_argument("--away-seconds", type=float, default=config.AWAY_SECONDS,
                        help=f"자리 이탈 판단 시간(초) (기본 {config.AWAY_SECONDS})")
    parser.add_argument("--experiment", nargs="?", const=str(DEFAULT_SCHEDULE), default=None,
                        help="평가 실험 모드: 시간표를 화면에 안내 (시간표 파일을 생략하면 10분 기본 시간표)")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"[오류] {args.camera}번 웹캠을 열 수 없습니다. 연결 상태나 카메라 권한을 확인하세요.")
        return 1

    print(f"[설정] 눈 감김 기준 EAR = {args.ear_threshold}, 졸음 판단 시간 = {args.drowsy_seconds}초,"
          f" 자리 이탈 판단 시간 = {args.away_seconds}초")
    print("[안내] c 키: 3초 동안 눈을 편하게 뜨고 화면 가운데를 보면,")
    print("       눈 감김 기준값과 '화면을 보는 방향'을 내게 맞게 자동으로 정합니다.")

    # 2단계: 눈 감김
    eye_detector = EyeStateDetector(
        ear_threshold=args.ear_threshold,
        drowsy_seconds=args.drowsy_seconds,
        smoothing=config.EAR_SMOOTHING,
        calibration_seconds=config.CALIBRATION_SECONDS,
        calibration_ratio=config.CALIBRATION_RATIO,
        head_down_threshold=config.HEAD_DOWN_EAR_THRESHOLD,
    )
    # 3단계: 얼굴 방향, 시선
    direction_estimator = DirectionEstimator(
        yaw_limit=config.GAZE_YAW_LIMIT_DEG,
        pitch_limit=config.GAZE_PITCH_LIMIT_DEG,
        head_down_deg=config.HEAD_DOWN_DEG,
        eye_deg_per_ratio=config.EYE_DEG_PER_RATIO,
        gaze_v_center=config.GAZE_V_CENTER,
        smoothing=config.ANGLE_SMOOTHING,
        calibration_seconds=config.CALIBRATION_SECONDS,
    )
    # 4단계: 자리 이탈
    presence_detector = PresenceDetector(away_seconds=args.away_seconds)
    # 5단계: 집중도 점수
    focus_scorer = FocusScorer(
        weights=config.FOCUS_WEIGHTS,
        window_seconds=config.SCORE_WINDOW_SECONDS,
        look_away_grace=config.LOOK_AWAY_GRACE_SECONDS,
        good=config.SCORE_GOOD,
        low=config.SCORE_LOW,
    )
    # 6단계: 알림, 세션 기록 (숫자만 저장)
    alerts = AlertManager(
        low_cooldown=config.LOW_ALERT_COOLDOWN_SECONDS,
        drowsy_cooldown=config.DROWSY_ALERT_COOLDOWN_SECONDS,
        show_seconds=config.ALERT_SHOW_SECONDS,
        sound=config.ALERT_SOUND,
    )
    recorder = SessionRecorder(Path(__file__).resolve().parent / config.SESSION_DIR,
                               interval=config.RECORD_INTERVAL_SECONDS)
    print(f"[기록] 숫자만 저장합니다 (사진·영상 저장 안 함): {recorder.path.name}")

    # 평가 실험 모드: 시간표 안내 (프로그램 판단에는 쓰지 않고, 기록에 '정답'으로만 남긴다)
    experiment = None
    if args.experiment:
        experiment = ExperimentGuide(load_schedule(args.experiment))
        alerts.sound = False  # 활동이 바뀔 때 울리는 소리와 헷갈리지 않게 알림 소리는 끈다
        print(f"[실험] 평가 실험 모드 ({experiment.total_seconds / 60:.1f}분, 활동 {len(experiment.segments)}개)")
        print("       1) c 키로 보정  2) e 키로 시작  3) 소리가 날 때마다 화면 아래 안내대로 활동을 바꾸기")

    exit_code = 0
    fps = 0.0
    prev_time = time.monotonic()
    eyes_were_closed = False  # 바로 앞 프레임에 눈을 감았었나 (3단계에서 씀)

    try:
        with FaceTracker() as tracker:
            while True:
                ok, frame = cap.read()  # 웹캠에서 사진 한 장(프레임)을 읽는다
                if not ok:
                    print("[오류] 웹캠 영상을 읽지 못했습니다.")
                    exit_code = 1
                    break

                # 좌우 반전: 거울처럼 보이게 해서 움직임이 자연스럽다
                frame = cv2.flip(frame, 1)
                height, width = frame.shape[:2]
                now = time.monotonic()

                # 1단계: 얼굴 랜드마크 찾기
                result = tracker.process(frame)
                face_found = len(result.face_landmarks) > 0

                eye_state = None
                direction = None
                if face_found:
                    face = result.face_landmarks[0]  # 한 명만 분석
                    matrix = result.facial_transformation_matrixes[0]  # 얼굴 회전 정보
                    draw_face_landmarks(frame, face)

                    # 3단계 먼저: 고개 각도와 시선
                    #   (2단계 눈 감김 판단에 '고개를 숙였는지'가 필요해서 먼저 계산한다.
                    #    대신 '눈을 감았는지'는 바로 앞 프레임 결과를 쓴다. 1/30초 차이라 괜찮다)
                    direction = direction_estimator.update(matrix, face, width, height, now,
                                                           eyes_closed=eyes_were_closed)

                    # 2단계: 눈 감김 (고개를 숙였으면 더 엄격한 기준값으로)
                    eye_state = eye_detector.update(face, width, height, now, head_down=direction.head_down)
                    eyes_were_closed = eye_state.is_closed

                    if eye_detector.calibration_done is not None:
                        print(f"[보정 완료] 눈 뜬 EAR = {eye_detector.last_open_ear:.3f}"
                              f" → 기준값 = {eye_detector.calibration_done}"
                              "  (잘 맞으면 focuseye/config.py의 EAR_THRESHOLD에 적어 두세요)")
                    if direction_estimator.calibration_done:
                        n = direction_estimator.neutral
                        print(f"[보정 완료] 화면을 보는 방향: 고개 좌우 {n['yaw']:+.1f}°, 위아래 {n['pitch']:+.1f}°"
                              " → 이제 이 방향이 0°입니다")

                    draw_eye_points(frame, [
                        eye_points(face, SCREEN_LEFT_EYE, width, height),
                        eye_points(face, SCREEN_RIGHT_EYE, width, height),
                    ])
                else:
                    # 얼굴이 안 보이면 눈·방향 기록을 지운다 (자리 이탈은 아래 4단계에서 판단)
                    eye_detector.reset()
                    direction_estimator.reset()
                    eyes_were_closed = False

                # 4단계: 자리 이탈 (얼굴이 보이는지를 시간과 함께 본다)
                presence = presence_detector.update(face_found, now)
                if presence.just_left:
                    print(f"[자리 이탈] {datetime.now():%H:%M:%S} 자리를 떠났습니다"
                          f" ({args.away_seconds:.0f}초 넘게 얼굴이 안 보임, {presence.away_count}번째)")
                if presence.just_returned:
                    print(f"[복귀] {datetime.now():%H:%M:%S} {presence.last_away_seconds:.0f}초 만에 돌아왔습니다"
                          f" (총 이탈 {presence.total_away_seconds:.0f}초)")

                # 5단계: 집중도 점수 (2·3·4단계 결과를 합친다)
                focus = focus_scorer.update(presence, eye_state, direction, now)

                # 6단계: 세션 기록(1초마다 숫자 저장)과 알림
                # 평가 실험: 시간표상 지금 할 일 (활동이 바뀌면 소리와 콘솔로 알림)
                exp = experiment.status(now) if experiment else None
                if exp and exp.changed:
                    play_alert_sound()
                    if exp.running:
                        print(f"[실험 {exp.segment}/{exp.total}] {exp.instruction_ko}")
                    elif exp.finished:
                        print("[실험] 끝! q 키로 종료하면 결과가 저장됩니다. → python tools/eval_experiment.py")

                recorder.update(now, focus, presence, eye_state, direction,
                                experiment=exp if exp and exp.running else None)
                alert_message = alerts.update(focus, now)

                # FPS 계산 (부드럽게 보이도록 이전 값과 섞는다)
                fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
                prev_time = now

                # 화면에 정보 표시
                #   자리 이탈 표시를 맨 먼저 그린다. (이탈 중이면 화면을 어둡게 하는데,
                #   나중에 그리면 다른 글자까지 어두워지기 때문)
                draw_presence(frame, presence)
                draw_status(frame, face_found, fps, sound_on=alerts.sound)
                draw_focus(frame, focus)
                draw_graph(frame, recorder.history, config.GRAPH_SECONDS, config.SCORE_GOOD, config.SCORE_LOW)
                if eye_state is not None:
                    draw_eye_state(frame, eye_state)
                    draw_direction(frame, direction, face)
                    draw_calibration(frame, max(eye_state.calibration_left, direction.calibration_left))
                    if eye_state.is_drowsy:
                        draw_drowsy_warning(frame)
                draw_alert(frame, alert_message)
                if experiment:
                    draw_experiment(frame, exp)

                cv2.imshow(WINDOW_NAME, frame)  # 화면에 보여주기만 하고 저장하지 않음

                # 키 입력 처리
                key = cv2.waitKey(1) & 0xFF
                if key == ord("c"):  # c: 보정 시작 (눈 기준값 + 화면을 보는 방향)
                    eye_detector.start_calibration(now)
                    direction_estimator.start_calibration(now)
                if key == ord("e") and experiment and not exp.started:  # e: 평가 실험 시작
                    experiment.start(now)
                if key == ord("m"):  # m: 알림 소리 켜기/끄기
                    alerts.sound = not alerts.sound
                    print(f"[알림] 소리 {'켬' if alerts.sound else '끔'}")
                if key == ord("q"):  # q 키나 창의 X 버튼을 누르면 종료
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break

    finally:
        # 정상 종료든 오류든 항상 실행: 카메라를 닫고 세션 기록을 마무리한다
        cap.release()
        cv2.destroyAllWindows()
        summary = recorder.close(away_count=presence_detector.away_count,
                                 low_alerts=alerts.low_alert_count)
        print_summary(summary, recorder.path)
    return exit_code


def print_summary(summary, path):
    """세션이 끝나면 요약을 콘솔에 보여 준다."""
    if not summary or summary["minutes"] == 0:
        return
    print("\n[세션 요약]")
    print(f"  시간: {summary['start'][11:]} ~ {summary['end'][11:]} ({summary['minutes']}분)")
    print(f"  평균 집중도: {summary['average_score']}점")
    print(f"  집중 {summary['focused_min']}분 / 책 {summary['reading_min']}분 / 딴 곳 {summary['distracted_min']}분"
          f" / 졸음 {summary['drowsy_min']}분 / 자리 비움 {summary['away_min']}분")
    print(f"  자리 이탈 {summary['away_count']}번, 졸음 {summary['drowsy_count']}번, 집중도 낮음 알림 {summary['low_alerts']}번")
    print(f"  기록 파일: sessions/{path.name}, sessions/summary.csv")
    print(f"  그래프 보기: python tools/plot_session.py")


if __name__ == "__main__":
    sys.exit(main())  # 종료 코드(0 또는 1)를 운영체제에 알려 준다
