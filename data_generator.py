"""물리 계산 + 가상 열기관 데이터 생성"""
import numpy as np
import pandas as pd

# 시뮬레이션을 위한 가정 범위 (실제 모든 열기관에 적용되는 값이 아님)
TH_RANGE = (500, 900)      # 고온 열원 온도 [K]
TC_RANGE = (280, 400)      # 저온 열원 온도 [K]
LOAD_RANGE = (0.2, 1.0)    # 부하율
RPM_RANGE = (1000, 5000)   # 회전 속도 [rpm]


def carnot_efficiency(TH, TC):
    """카르노 효율: 두 열원 사이에서 가능한 최대 효율"""
    return 1 - TC / TH


def simulated_efficiency(TH, TC, load, rpm):
    """모의 실제 효율 (노이즈 없음) = 카르노 효율 x 가상의 손실 계수"""
    load_factor = 0.72 + 0.22 * (1 - ((load - 0.72) / 0.72) ** 2)
    rpm_factor = 0.92 - 0.12 * ((rpm - 3000) / 2000) ** 2
    return carnot_efficiency(TH, TC) * load_factor * rpm_factor


def energy_balance(QH, eta):
    """에너지 보존 법칙 QH = W + QC"""
    W = QH * eta
    QC = QH - W
    return W, QC


def generate_data(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    TH = rng.uniform(*TH_RANGE, n)
    TC = rng.uniform(*TC_RANGE, n)
    load = rng.uniform(*LOAD_RANGE, n)
    rpm = rng.uniform(*RPM_RANGE, n)

    # 측정 오차를 흉내 낸 작은 노이즈 추가
    eta = simulated_efficiency(TH, TC, load, rpm) + rng.normal(0, 0.003, n)
    eta = np.clip(eta, 0.01, carnot_efficiency(TH, TC) * 0.95)

    return pd.DataFrame(
        {"TH": TH, "TC": TC, "load": load, "rpm": rpm, "efficiency": eta}
    )
