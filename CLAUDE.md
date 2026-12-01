# CLAUDE.md

FocusEye+ 작업 시 지켜야 할 규칙. 프로젝트 소개는 README.md 참고.

## 프로젝트 한 줄 요약

웹캠 영상에서 얼굴·눈을 인식해 눈 감김, 얼굴 방향, 시선 방향, 자리 이탈을 분석하고
집중도를 0~100점과 그래프로 보여 주며, 집중도가 낮으면 알리는 Python 프로그램.

## 반드시 지킬 원칙

1. **얼굴 영상·사진을 절대 파일로 저장하지 않는다.**
   - `cv2.imwrite`, `cv2.VideoWriter`, 스크린샷 저장 등 금지.
   - 저장 가능한 것은 숫자 데이터(점수, 시각, 각도, 상태 등)뿐.
   - 예외: 숫자 기록으로 그린 '그래프 그림'(`tools/plot_session.py --save`)은 얼굴이 아니므로 저장 가능.
   - 공부 기록 `sessions/`는 숫자만 있지만 개인 기록이라 `.gitignore`로 GitHub에 올리지 않는다.
   - 영상을 인터넷으로 보내지 않는다. 분석은 모두 로컬에서.
2. **주석은 한국어로, 고등학생이 이해할 수 있게 쉽게** 쓴다.
   - 사용자는 코드를 이해하면서 진행하고 싶어 한다. 왜 그렇게 하는지도 짧게 설명.
   - 화면(`cv2.putText`)에 쓰는 글자는 영어 (OpenCV 기본 글꼴이 한글 미지원).
3. **단계별로 진행한다.** 요청받은 단계까지만 구현하고, 다음 단계 코드는 미리 만들지 않는다.
   - 단계가 끝나면 사용자가 확인할 항목을 알려 준다.
4. 코드는 단순하게. 고급 문법·과한 추상화보다 읽기 쉬운 코드를 우선한다.
5. **`data/` 폴더(외부 데이터셋, 예: CEW)는 절대 커밋·push하지 않는다.** 재배포 금지 데이터다.
   - `.gitignore`에 `data/`가 들어 있다. `git add -f`로 강제로 넣지 않는다.
   - 데이터셋 파일을 다른 폴더로 복사하거나, 일부를 잘라 저장소에 넣지도 않는다 (테스트용 샘플 포함).
   - 커밋 전에 `git status`로 `data/` 안의 파일이 없는지 확인한다.

## 여러 컴퓨터에서 작업

사용자는 여러 컴퓨터(Windows/Mac, 클라우드 세션)를 오가며 작업한다.
- **작업 시작 시 `PROGRESS.md`를 먼저 읽고** 현재 단계와 사용자 확인 결과를 파악한다.
- **작업이 끝나면 `PROGRESS.md`를 갱신**한다 (현재 상태, 확인 목록, 작업 일지 한 줄).
- README 단계 체크박스, CLAUDE.md 단계 목록도 함께 맞춘다.
- 패키지를 추가하면 `requirements.txt`에 넣는다 (`setup.bat`/`setup.sh`가 이 파일로 설치).
- 컴퓨터마다 다른 것(`.venv/`, `models/`, `data/`)은 커밋하지 않는다.

## 개발 단계 (진행 상황은 README 체크박스와 맞춘다)

1. 웹캠 화면 + 얼굴 랜드마크 표시 ← 완료
2. 눈 감김 감지 ← 완료 (EAR + 감은 시간, c 키 보정)
3. 얼굴 방향, 시선 방향 추정 ← 완료 (고개+눈동자 합산 시선, 고개 숙임 시 엄격한 EAR 기준)
4. 자리 이탈 감지 ← 완료 (얼굴이 5초 넘게 안 보이면 AWAY, 횟수·총 시간)
5. 집중도 점수 계산 ← 완료 (상태 6가지 분류, 최근 60초 시간 평균 × 100)
6. 그래프, 알림, 세션 기록 ← 완료 (화면 아래 5분 그래프, 졸음·집중도 낮음 알림, sessions/ 숫자 CSV)

## 기술 메모

- **MediaPipe 1.2.3 고정.** 1.x에는 `mp.solutions`(예전 face_mesh)가 없다.
  `mediapipe.tasks.python.vision.FaceLandmarker` (Tasks API)만 사용한다.
  - 실행 모드는 `RunningMode.VIDEO`, `detect_for_video(image, timestamp_ms)` 호출.
    timestamp는 반드시 계속 증가해야 한다 (`FaceTracker.process`가 처리).
  - 그리기는 `vision.drawing_utils`, `vision.drawing_styles`, `vision.FaceLandmarksConnections`.
  - 모델 파일 `models/face_landmarker.task`는 첫 실행 시 자동 다운로드 (git 제외).
- 랜드마크는 478개. 0~467 얼굴, 468~477 홍채(눈동자). 좌표 x, y는 0~1 비율.
- `output_facial_transformation_matrixes=True`가 켜져 있음 → 3단계 고개 각도 계산에 사용.
- OpenCV는 `opencv-contrib-python`만 쓴다 (mediapipe 의존성). `opencv-python`을 추가하면 충돌.
- 프레임은 `cv2.flip(frame, 1)`로 좌우 반전된 상태로 분석한다 (거울 화면).
  좌/우 판단 로직을 짤 때 이 점을 고려할 것. 좌우 이름은 **화면 기준**으로 통일한다
  (예: `SCREEN_LEFT_EYE` = 화면 왼쪽에 보이는 눈 = 랜드마크 33, 160, 158, 133, 153, 144).
- 거리 계산은 반드시 픽셀 좌표로 (x × width, y × height). 0~1 비율 그대로 재면 가로세로가 왜곡된다.
- 조절 가능한 기준값은 `focuseye/config.py`에 모으고, 쉬운 한국어로 "바꾸는 법"을 주석에 쓴다.
  필요하면 `main.py`에 같은 이름의 명령줄 옵션도 만든다.
- 판단 로직(`EyeStateDetector.update` 등)은 시각 `now`를 인자로 받는다 → 가짜 시간으로 테스트 가능.
- 눈 뜬 EAR은 사람·표정마다 크게 다르다 (테스트 사진 0.20~0.55). 기본 기준값 0.18 + `c` 키 보정.
- CEW 눈 감은 사진 1172장 검증: 감은 EAR 중앙값 0.052, 기준값 0.18이면 98.5% 맞힘 → 0.18 유지.
  눈 뜬 사진 데이터는 아직 없음 (뜬 눈 오판율 미검증). 근거 없이 기준값을 바꾸지 않는다.
- 사용자 웹캠 실측(2026-11-30): 눈 뜸 EAR 0.31, 감음 0.11 (CEW 사진 중앙값 0.05보다 높음).
  → 고개 숙임용 기준 0.10은 사용자의 감은 눈(0.11)을 못 잡을 수 있다. 책 보기 테스트 값을 받아 재조정 예정.
- 각 단계의 원리 설명은 `docs/stageN_*.md`에 보고서용으로 쓴다 (사용자가 보고서에 활용).
- 3단계 좌표 규칙 (사진 실험으로 확인): 변환 행렬 좌표는 x = 화면 오른쪽, y = 위, z = 카메라 쪽.
  - 고개 각도는 "얼굴 앞방향 화살표 − 얼굴→카메라 방향"으로 잰다 (얼굴이 화면 위쪽에 찍히면
    카메라를 봐도 화살표가 아래를 향하는 문제 때문). yaw + = 화면 오른쪽, pitch + = 위, roll + = 시계 방향.
  - 눈동자: 468 = 화면 왼쪽 눈(33-133), 473 = 화면 오른쪽 눈(362-263).
    눈꼬리 선 기준 비율(눈꺼풀 기준 아님). 시선 = 고개 각도 + (비율 − 정면 비율) × 140°.
  - 고개 숙임(head pitch < -20°)이면 눈 감김 기준을 min(평소, 0.10)으로 엄격하게.
    숙임 판단은 고개 각도만 사용 (눈 감으면 눈동자를 믿을 수 없어서). 숙여도 눈 감김을 무시하지는 않는다.
  - main.py에서 3단계를 먼저 계산하고(head_down 필요), 눈 감음 여부는 앞 프레임 값을 쓴다.
  - `c` 키 보정은 2단계(EAR 기준)와 3단계(정면 방향)를 같은 3초 동안 함께 한다.
- 4단계: 상태 PRESENT / CHECKING(잠깐 안 보임) / AWAY(AWAY_SECONDS 이상). 비운 시간은 얼굴이
  처음 사라진 시각부터 센다. 이탈 횟수·총 시간은 메모리에만 있다 (파일 저장은 6단계).
  `draw_presence`는 이탈 시 화면을 어둡게 하므로 다른 그리기보다 먼저 호출한다.
- 5단계: 상태 우선순위 AWAY > UNKNOWN(CHECKING, 계산 제외) > DROWSY > READING(고개 숙임) >
  DISTRACTED(화면 밖 2초 초과) > FOCUSED. 점수는 프레임 수가 아니라 시간(dt) 가중 평균, dt는 최대 1초.
  상태 점수(FOCUS_WEIGHTS)는 설계자가 정한 값이며 실험 근거가 없다 → 문서에도 그렇게 밝힌다.
  알림·그래프·파일 저장은 6단계 범위라 5단계에서는 만들지 않았다.
- 6단계: 알림은 '졸음 시작'(소리, 10초 쉼)과 'LOW이면서 지금 DISTRACTED/DROWSY'(소리+문구, 60초 쉼)만.
  자리 비움 중이나 돌아와 화면을 보는 중에는 울리지 않는다. 소리는 기다리지 않고 재생(영상 멈춤 방지),
  실패해도 무시. `m` 키로 음소거. 세션 기록은 1초마다 flush, main.py의 try/finally에서 항상 close()
  (summary.csv 이어 쓰기: BOM은 새 파일일 때만). 키 안내 줄은 화면 아래(그래프 위)에 그린다.

## 파일 구조

- `main.py`: 웹캠 루프 (읽기 → 분석 → 그리기 → 표시, q로 종료)
- `focuseye/face_tracker.py`: `FaceTracker` 클래스, 모델 다운로드
- `focuseye/config.py`: 사용자가 바꿀 수 있는 기준값 모음
- `focuseye/eye_state.py`: 2단계 EAR 계산, 눈 감김·졸음 판단, 보정 (`EyeStateDetector`)
- `focuseye/head_gaze.py`: 3단계 고개 각도, 눈동자 비율, 시선, 화면 보는지, 고개 숙임 (`DirectionEstimator`)
- `focuseye/presence.py`: 4단계 자리 이탈 판단 (`PresenceDetector`)
- `focuseye/focus_score.py`: 5단계 상태 분류와 집중도 점수 (`FocusScorer`)
- `focuseye/alerts.py`: 6단계 알림 규칙과 소리 (`AlertManager`, `play_alert_sound`)
- `focuseye/session_log.py`: 6단계 세션 기록 (`SessionRecorder`) → `sessions/` (git 제외)
- `tools/plot_session.py`: 세션 CSV로 matplotlib 그래프 (창 표시, `--save`로 PNG)
- `focuseye/drawing.py`: 랜드마크·상태 텍스트·EAR 막대·졸음 경고·고개 화살표·시선·자리 상태 그리기
- `docs/`: 단계별 원리 설명 (보고서용), `dataset_cew.md` (CEW 출처·라이선스)
- `tools/eval_ear_photos.py`: 사진 데이터셋으로 EAR 기준값별 정확도 검증 (웹캠 불필요)
  - 폴더/파일 이름의 `close`/`open`으로 라벨을 정한다. `--list`로 구조 먼저 확인.
  - `FaceTracker(image_mode=True)` 사용 (사진마다 독립 분석. VIDEO 모드는 앞 사진 정보가 섞임).
  - 결과: `results/ear_threshold_accuracy.csv` (요약, 커밋 가능),
    `data/results/ear_per_image.csv` (데이터셋 파일 이름 포함 → data/ 안, 커밋 안 됨). 사진 저장 금지.
- `results/`: 검증 결과 숫자 요약 CSV
- 데이터 과학 발표 (`docs/presentation/`):
  - `tools/extract_photo_features.py` → `data/features/*.csv` (CEW, 전처리 단계별 found_raw/margin/final 기록)
  - `tools/collect_webcam.py` → `data/webcam/*.csv` (키 1~5 = open/closed/reading/head_down_closed/smile,
    3초 카운트다운 후 10초 기록, 끝까지 마친 기록만 저장. 사진·영상 저장 금지)
  - `tools/eda_report.py` → `docs/presentation/generated/` (표 md + figures/*.png, 커밋 가능) +
    `data/processed/` (전처리 결과, 커밋 안 됨). 발견한 특징 문장의 결론은 숫자로 정해진다 (고정 문구 금지).
  - 생성 결과에 데이터셋 파일 이름을 넣지 않는다. 가짜 데이터로 테스트한 generated 결과는 커밋하지 않는다.
  - `.gitignore`의 `*.png` 예외는 `docs/presentation/generated/figures/*.png`뿐 (숫자 그래프만).
  - `tools/train_models.py` → `generated/model_results.md` + fig5~8. 모델: ① EAR<0.18 규칙, (참고) 현재 프로그램 규칙,
    ② 로지스틱(표준화), ③ 결정 트리(깊이 3). 입력 ear_left, ear_right, head_pitch, head_yaw. 양성 = 감음.
    웹캠은 take 단위로 훈련/테스트 분리(누수 방지), 시드 42. 결론 기준(F1 +0.03, 트리 허용 0.01)은 결과 전에 고정 → 바꾸지 말 것.
    실제 데이터 결과를 확인하기 전에는 프로그램(eye_state.py) 판단 방식을 바꾸지 않는다.
    CEW 100×100과 고해상도는 같은 사진일 가능성이 높다(감음 둘 다 1192장) → train_models는 둘 다 있으면 100×100만 쓴다
    (`--include-highres`로 둘 다). 결과 문장(한계 등)은 웹캠 데이터 유무에 따라 달라진다 — 고정 문구 금지.
  - 실제 결과 (2026-12-01, CEW 100×100만, 훈련 1,677 / 테스트 719): F1 규칙 0.961 / 로지스틱 0.969 / 트리 0.962.
    F1 최고는 로지스틱(+0.008), 두 모델 차이 0.007 ≤ 0.01 → 미리 정한 규칙대로 트리가 대표(+0.001). 어느 쪽이든 < 0.03 → 규칙 유지.
    규칙: 놓친 졸음 3(재현율 0.991, 최소), 잘못된 경고 25 (1.5초 조건·c 보정으로 보완). 현재 프로그램 규칙은 놓친 졸음 4(1장 차이).
    고개 20° 넘게 숙인 사진 2.0% → 고개 숙임 규칙은 웹캠 데이터로 확인 필요. (두 판 함께 썼을 때는 규칙 F1 0.975였음)
  - 발표 원고: `docs/presentation/ppt_script.md`, `poster_layout.md`가 최신. 감은 눈 비율은 98.4%(eda_findings, 1,169장)로 통일.
    웹캠 확인은 1·2단계(FPS 30)만 — '실시간 프로그램 완성'처럼 쓰지 말고 '6단계까지 구현, 1·2단계 웹캠 확인'으로 쓴다.
  - 평가 실험: `main.py --experiment` (+ `e` 키 시작) → `focuseye/experiment.py`가 `experiments/schedule_10min.csv`
    안내, 활동 바뀔 때 소리. 세션 CSV에 exp_segment/exp_t/exp_activity(정답)만 추가 기록 — 판단 로직에는 절대 쓰지 않는다.
    실험 중 알림 소리는 끔. `tools/eval_experiment.py`: 활동→정답 ACTIVITY_TRUTH(screen→FOCUSED, book→READING,
    phone→DISTRACTED, eyes_closed→DROWSY, away→AWAY), 각 활동 처음 6초 제외, 반응 시간 따로, fig9·fig10.
- `data/`: 외부 데이터셋 (CEW 등). git 제외, 재배포 금지. 컴퓨터마다 직접 받아 넣는다.
- `setup.bat` / `setup.sh`: 새 컴퓨터용 설치 스크립트 (.venv 생성 + requirements 설치)
- `run.bat`: Windows 더블클릭 실행 (.venv 켜기 → `python main.py`, 오류 시 창 멈춤)
  - `main.py`는 오류면 종료 코드 1을 돌려줘야 한다 (run.bat이 이것으로 오류를 판단).
  - `.bat` 파일의 화면 메시지(echo)는 영어, 주석(REM)은 한국어. 맨 위에 `chcp 65001`.
- `PROGRESS.md`: 진행 상태·확인 목록·작업 일지
- 새 분석 기능은 `focuseye/` 안에 기능별 모듈로 추가한다 (예: `eye_state.py`).

## 테스트

- 개발 환경(클라우드)에는 웹캠이 없다. 웹캠 동작 확인은 사용자 PC에서 한다.
- 로직 검증은 얼굴 사진을 `FaceTracker.process()`에 넣어 확인할 수 있다.
  테스트용 이미지는 저장소에 커밋하지 않는다.
- 리눅스 컨테이너에서는 `libegl1`, `libgles2`가 없으면 MediaPipe가 로드되지 않는다.
