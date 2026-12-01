# 데이터 과학 수행평가 발표 자료 (FocusEye+)

웹캠 기반 학습 집중도 분석 프로젝트를 데이터 과학 평가 기준에 맞춰 정리한 폴더입니다.

## 이 폴더의 파일

| 파일 | 내용 | 평가 기준 |
|---|---|---|
| [01_data_collection.md](01_data_collection.md) | 데이터 수집 방법 두 가지 (CEW 사진, 내 웹캠) | ② 데이터 수집 |
| [02_data_structure.md](02_data_structure.md) | 데이터별 출처, 샘플 수, 열(변수)의 뜻, 정답(라벨) | ③ 구조 파악 |
| [03_preprocessing.md](03_preprocessing.md) | 전처리 단계와 이유, 전/후 비교 | ⑥ 전처리 |
| [04_eda.md](04_eda.md) | EDA 그래프 읽는 법, 발견한 특징 | ④ 분석, ⑤ 시각화 |
| [05_vibe_coding_process.md](05_vibe_coding_process.md) | AI(바이브코딩)로 만든 과정: 프롬프트 의도, 오류를 찾아 고친 기록 | ⑧ 구현 과정 |
| [06_model_selection.md](06_model_selection.md) | 후보 모델 3개 비교, 입력·정답, 훈련/테스트 나누기, 평가 지표, 결론 기준 | ⑦ 모델 선정 |
| [07_evaluation_conclusion.md](07_evaluation_conclusion.md) | 성능 평가 그래프 읽는 법, 틀린 사례 분석, 결론 | ⑧ 구현, ⑨ 성능 평가, ⑩ 결론 |
| [08_experiment.md](08_experiment.md) | 평가 실험: 10분 시간표로 프로그램 전체의 상태 판단 정확도 측정 | ⑨ 성능 평가, ⑩ 결론 |
| [slides_outline.md](slides_outline.md) | **발표 슬라이드 10장 구성**: 장마다 문장·숫자·그래프 파일 (✅ 실측 / ⏳ 실행 후 채우기) | ⑪ 발표 |
| [poster_summary.md](poster_summary.md) | **포스터 3단 요약** (문제와 데이터 / 분석과 AI 구현 / 성능과 결론) | ⑪ 발표 |
| [ppt_script.md](ppt_script.md) | **PPT 최종 원고**: 12장 + 예비 2장, 장마다 슬라이드 글·그래프·발표 대본, 예상 질문, 제출 체크, 동료 평가 메모 | ①~⑬ |
| [poster_layout.md](poster_layout.md) | **포스터 최종 원고**: 3단 배치도, 칸마다 들어갈 글·표·그림, 디자인 팁 | ①~⑩ |
| `generated/` | **내 컴퓨터에서 스크립트를 실행하면 자동으로 생기는** 실제 숫자 표와 그래프 | ②~⑩ |

> `generated/` 폴더는 실제 데이터가 있는 컴퓨터에서 아래 명령을 실행해야 생깁니다.
> (CEW 데이터와 웹캠 기록은 GitHub에 올리지 않기 때문에, 개발 환경에는 없습니다.)

## 내 컴퓨터에서 실행하는 순서

프로젝트 폴더(AI)에서 가상환경을 켠 뒤 실행합니다.

```bash
git pull
```

```bash
setup.bat
```

`setup.bat`은 새 패키지(pandas)를 설치하기 위해 한 번 실행합니다. Mac은 `bash setup.sh`.

**① CEW 사진에서 숫자 뽑기**: 100×100 버전을 `data/dataset_B_FacialImages/`에 압축 해제한 뒤

```bash
python tools/extract_photo_features.py --list
```

```bash
python tools/extract_photo_features.py
```

**② 내 웹캠으로 숫자 모으기**: 라벨마다 2~3번씩(1번 = 10초) 기록하는 것을 추천합니다.

```bash
python tools/collect_webcam.py
```

**③ 표·그래프·발견한 특징 만들기**

```bash
python tools/eda_report.py
```

**④ 모델 학습·비교** (③ 다음에 실행)

```bash
python tools/train_models.py
```

**⑤ 평가 실험 (10분)**: `c` 보정 → `e` 시작 → 화면 안내대로 활동 → 끝나면 `q`

```bash
python main.py --experiment
```

```bash
python tools/eval_experiment.py
```

**⑥ 결과 올리기**: `generated/`에는 숫자 요약과 그래프만 들어 있습니다.

```bash
git add docs/presentation/generated
```

```bash
git commit -m "발표용 EDA 결과"
```

```bash
git push
```

## 발표 슬라이드와 연결

| 슬라이드 | 내용 | 쓸 자료 |
|---|---|---|
| 1. 표지 | FocusEye+ 웹캠 기반 학습 집중도 분석 | 프로그램 실행 화면 |
| 2. 문제 정의 | 온라인 학습 중 집중력 저하, 스스로 집중 상태를 알기 어려움. 목표: **눈 감김(졸음) 분류** + 집중도 점수 | 계획서 |
| 3. 데이터 수집·구조 | CEW 사진 + 내 웹캠 숫자 기록 | 01, 02, `generated/data_structure.md` |
| 4. 전처리 | 얼굴 못 찾은 데이터 처리, 여백·확대, 결측값·이상치 | 03, `generated/preprocessing.md`, 그림 1 |
| 5. EDA | 눈 뜸/감음 분포, CEW vs 웹캠, 고개 각도의 영향 | 04, `generated/eda_findings.md`, 그림 2~4 |
| 6. 모델 선정 | 기준값 규칙 vs 로지스틱 회귀 vs 결정 트리, 선정 이유, 결론 기준 | 06 |
| 7. 바이브코딩 구현 | 프롬프트 전략, 오류 수정·검증 기록 | 05, 프로그램 화면 |
| 8. 성능 평가 | ① 눈 뜸/감음 모델: 정확도·정밀도·재현율·F1, 혼동행렬 ② **실제 상황 실험**: 활동별 정확도, 혼동행렬, 반응 시간 | 07, 08, `generated/model_results.md`, `generated/experiment_results.md`, 그림 5~10 |
| 9. 결론 | 프로그램에 쓸 방식, 문제 해결 여부, 한계, 개선 방향 | `generated/model_results.md` 7절, 07 |
| 10. 마무리 | 핵심 3줄 요약, Q&A | |

## 개인정보와 라이선스

- 얼굴 사진·영상은 저장하지 않습니다. 모든 데이터는 **숫자(EAR, 각도)**입니다.
- CEW 데이터셋은 **연구·비상업적 이용, 재배포 금지**입니다. `data/`는 GitHub에 올리지 않고, 발표에는 숫자 요약과 그래프만 씁니다. 출처: [../dataset_cew.md](../dataset_cew.md)
- 내 웹캠 기록도 `data/webcam/`에만 두고 GitHub에 올리지 않습니다.
