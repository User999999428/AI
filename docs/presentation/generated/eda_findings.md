# EDA: 그래프에서 발견한 특징 (자동 생성 초안)

> 자동 생성: 2026-12-01 14:04 · `python tools/eda_report.py`

> 숫자는 데이터에서 자동으로 계산했습니다. 발표 전에 그래프와 함께 확인하고 문장을 다듬으세요.

![fig1_preprocessing.png](figures/fig1_preprocessing.png)
![fig2_ear_hist_cew.png](figures/fig2_ear_hist_cew.png)
![fig3_cew_vs_webcam.png](figures/fig3_cew_vs_webcam.png)
![fig4_pitch_vs_ear.png](figures/fig4_pitch_vs_ear.png)

1. **[cew_100] 눈 뜸과 눈 감음의 EAR은 뚜렷하게 나뉜다.** 눈 뜸 중앙값 0.295, 눈 감음 중앙값 0.048. 평소 기준값 0.18을 쓰면 눈 뜬 사진의 9.0%가 '감음'으로, 눈 감은 사진의 1.2%가 '뜸'으로 잘못 분류된다 (그림 2).
2. **[cew_highres] 눈 감은 사진의 EAR 분포.** 중앙값 0.053, 0.18 미만 98.4%, 0.10 미만 83.3% (그림 2). 눈 뜬 사진이 없어 두 분포의 겹침은 알 수 없다.
3. **사진 데이터에는 고개를 숙인 얼굴이 드물다.** 고개를 20° 넘게 숙인(pitch < -20°) 사진은 2.0%이다 (그림 4). 그래서 사진만으로는 '책을 읽으려고 고개를 숙였을 때'를 분석하기 어렵다 → 웹캠 데이터가 필요하다.
