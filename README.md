# AI 기반 열기관 효율 예측 및 최적 운전 조건 탐색

## 실행 (PC, Python 3.10 이상)
    pip install -r requirements.txt
    streamlit run app.py

웹 화면 없이 확인하려면
    python model.py        # 성능, 변수 중요도
    python optimizer.py    # 최적 조건 탐색
    python experiments.py  # 실험 그래프를 results 폴더에 저장

## 파일
- data_generator.py : 카르노 효율, 에너지 보존, 가상 데이터 3000개
- model.py          : 랜덤 포레스트 (AI 단독 / 물리+AI 결합), 80:20 평가
- optimizer.py      : 부하율, 회전 속도 격자 탐색
- experiments.py    : 탐구 실험 1~3 그래프
- app.py            : 웹 화면

## 처음 설계안에서 바꾼 점
1. 최적화에서 온도를 고정. 온도까지 탐색하면 답이 항상 TH 최대, TC 최소.
2. '물리+AI 결합' 모델을 추가해 원래 모델과 비교.
3. model.py에서 학습을 두 번 하던 부분 제거.

## 보고서에 꼭 적을 한계
- 학습 데이터는 직접 정한 손실 공식으로 만든 가상 데이터이다.
  따라서 성능 수치는 그 공식을 얼마나 잘 배웠는지를 뜻한다.
- 최적 부하율 72%, 3000 rpm은 발견한 결과가 아니라 가정한 값이다.
- '물리+AI 결합'이 유리한 것은 데이터를 '카르노 효율 x 손실 계수'로
  만들었기 때문이기도 하다. 실제 기관에서는 따로 검증해야 한다.
