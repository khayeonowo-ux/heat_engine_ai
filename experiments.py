"""탐구 실험 1~3 그래프. 직접 실행하면 results 폴더에 PNG로 저장"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 화면 창 없이 그리기 (웹, 파일 저장용)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from data_generator import TC_RANGE, carnot_efficiency, simulated_efficiency
from model import predict_efficiency, train_models

# 운영체제별 한글 글꼴 선택
_installed = {f.name for f in font_manager.fontManager.ttflist}
for _font in ("Malgun Gothic", "AppleGothic", "NanumGothic",
              "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if _font in _installed:
        plt.rcParams["font.family"] = _font
        break
plt.rcParams["axes.unicode_minus"] = False

NAMES = {"TH": "고온 열원 온도", "TC": "저온 열원 온도",
         "load": "부하율", "rpm": "회전 속도"}


COLORS = {"AI 단독": "tab:red", "물리+AI 결합": "tab:blue"}


def _compare(ax, models, data, x, xlabel, show_carnot=True):
    if show_carnot:
        ax.plot(x, carnot_efficiency(data["TH"], data["TC"]) * 100,
                "--", color="gray", label="카르노 효율")
    ax.plot(x, simulated_efficiency(
        data["TH"], data["TC"], data["load"], data["rpm"]) * 100,
        color="black", label="모의 실제 효율")
    for name, model in models.items():
        ax.plot(x, predict_efficiency(model, data) * 100,
                color=COLORS[name], alpha=0.8, label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("열효율 (%)")
    ax.grid(alpha=0.3)
    ax.legend()


def experiment1(models, TH=700, load=0.7, rpm=3000):
    TC = np.linspace(*TC_RANGE, 121)
    data = pd.DataFrame({"TH": TH, "TC": TC, "load": load, "rpm": rpm})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    _compare(ax, models, data, TC, "저온 열원 온도 (K)")
    ax.set_title(f"실험 1. 온도에 따른 효율 (TH={TH} K, "
                 f"부하율 {load * 100:.0f}%, {rpm} rpm)")
    fig.tight_layout()
    return fig


def experiment2(models, TH=700, TC=300):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    load = np.linspace(0.2, 1.0, 81)
    d = pd.DataFrame({"TH": TH, "TC": TC, "load": load, "rpm": 3000})
    _compare(axes[0], models, d, load * 100, "부하율 (%)", show_carnot=False)
    axes[0].set_title("부하율의 영향 (3000 rpm)")
    rpm = np.linspace(1000, 5000, 81)
    d = pd.DataFrame({"TH": TH, "TC": TC, "load": 0.7, "rpm": rpm})
    _compare(axes[1], models, d, rpm, "회전 속도 (rpm)", show_carnot=False)
    axes[1].set_title("회전 속도의 영향 (부하율 70%)")
    fig.suptitle(f"실험 2. 온도가 같을 때 운전 조건의 영향 "
                 f"(TH={TH} K, TC={TC} K)")
    fig.tight_layout()
    return fig


def importance_chart(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (name, r) in zip(axes, results.items()):
        keys = list(r["importance"])[::-1]
        bars = ax.barh([NAMES[k] for k in keys],
                       [r["importance"][k] for k in keys], color=COLORS[name])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set_xlim(0, max(r["importance"].values()) * 1.2)
        ax.set_title(name)
    fig.suptitle("변수 중요도 (두 모델은 학습 대상이 다름)")
    fig.tight_layout()
    return fig


def experiment3(results):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, (name, r) in zip(axes, results.items()):
        y, p = r["y_test"] * 100, r["pred"] * 100
        ax.scatter(y, p, s=10, alpha=0.5, color=COLORS[name])
        lim = [y.min(), y.max()]
        ax.plot(lim, lim, "--", color="black", label="예측 = 실제")
        ax.set_xlabel("모의 실제 효율 (%)")
        ax.set_title(f"{name}  MAE={r['mae'] * 100:.2f}%p, R²={r['r2']:.3f}")
        ax.legend()
    axes[0].set_ylabel("AI 예측 효율 (%)")
    fig.suptitle("실험 3. 테스트 데이터 예측 비교")
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    models, results = train_models()
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    for name, fig in {
        "exp1_temperature": experiment1(models),
        "exp2_load_rpm": experiment2(models),
        "exp2_importance": importance_chart(results),
        "exp3_prediction": experiment3(results),
    }.items():
        fig.savefig(out / f"{name}.png", dpi=150)
        print("저장:", out / f"{name}.png")
