"""주어진 온도에서 효율이 가장 높은 부하율, 회전 속도 찾기 (격자 탐색)

온도까지 함께 탐색하면 답이 항상 'TH 최대, TC 최소'가 되어 의미가 없으므로
온도는 고정하고 조절 가능한 운전 변수만 탐색한다.
"""
import numpy as np
import pandas as pd

from data_generator import LOAD_RANGE, RPM_RANGE, simulated_efficiency
from model import predict_efficiency, train_models


def find_best_condition(model, TH, TC):
    loads, rpms = np.meshgrid(
        np.linspace(*LOAD_RANGE, 81), np.linspace(*RPM_RANGE, 81)
    )
    grid = pd.DataFrame(
        {"TH": TH, "TC": TC, "load": loads.ravel(), "rpm": rpms.ravel()}
    )
    grid["predicted"] = predict_efficiency(model, grid)
    # 검증용: 데이터를 만든 공식으로 계산한 값
    grid["simulated"] = simulated_efficiency(TH, TC, grid["load"], grid["rpm"])

    ai_best = grid.loc[grid["predicted"].idxmax()]
    true_best = grid.loc[grid["simulated"].idxmax()]
    return ai_best, true_best


if __name__ == "__main__":
    models, _ = train_models()
    for TH, TC in ((550, 380), (700, 300), (850, 320)):
        print(f"TH={TH} K, TC={TC} K")
        for name, model in models.items():
            ai, true = find_best_condition(model, TH, TC)
            print(f"  {name}: 부하율 {ai['load'] * 100:.0f}%, "
                  f"{ai['rpm']:.0f} rpm, "
                  f"모의 실제 효율 {ai['simulated'] * 100:.2f}%")
        print(f"  공식상 최적: 부하율 {true['load'] * 100:.0f}%, "
              f"{true['rpm']:.0f} rpm, "
              f"모의 실제 효율 {true['simulated'] * 100:.2f}%")
