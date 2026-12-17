"""웹 화면: streamlit run app.py"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data_generator import carnot_efficiency, energy_balance
from experiments import (experiment1, experiment2, experiment3,
                         importance_chart)
from model import predict_efficiency, train_models
from optimizer import find_best_condition


@st.cache_resource  # 학습은 처음 한 번만
def load_models():
    return train_models()


def show(fig):
    st.pyplot(fig)
    plt.close(fig)  # 그래프가 메모리에 쌓이지 않게 닫기


models, results = load_models()

st.title("AI 열기관 효율 예측 시스템")
st.caption("가상 데이터로 학습한 시뮬레이션 모델입니다. "
           "실제 열기관의 성능을 보장하지 않습니다.")

st.sidebar.header("운전 조건")
# 예측과 최적 조건 탐색에 사용할 모델
choice = st.sidebar.radio("AI 모델", ["물리+AI 결합", "AI 단독"])
model = models[choice]
TH = st.sidebar.slider("고온 열원 온도 (K)", 500, 900, 700)
TC = st.sidebar.slider("저온 열원 온도 (K)", 280, 400, 300)
load = st.sidebar.slider("부하율 (%)", 20, 100, 70)
rpm = st.sidebar.slider("회전 속도 (rpm)", 1000, 5000, 3000, step=100)
QH = st.sidebar.number_input("공급 열량 (kJ)", min_value=1.0, value=500.0)

tab1, tab2, tab3, tab4 = st.tabs(
    ["효율 예측", "최적 조건", "탐구 실험", "모델 성능"])

with tab1:
    data = pd.DataFrame(
        [{"TH": TH, "TC": TC, "load": load / 100, "rpm": rpm}])
    eta = float(predict_efficiency(model, data)[0])
    carnot = carnot_efficiency(TH, TC)
    W, QC = energy_balance(QH, eta)

    c1, c2 = st.columns(2)
    c1.metric("AI 예측 열효율", f"{eta * 100:.2f}%")
    c2.metric("카르노 최대 효율", f"{carnot * 100:.2f}%")
    c1.metric("외부에 한 일 W", f"{W:.1f} kJ")
    c2.metric("방출 열량 QC", f"{QC:.1f} kJ")
    st.write(f"에너지 보존: {QH:.1f} = {W:.1f} + {QC:.1f} (kJ)")

with tab2:
    st.write(f"온도를 TH={TH} K, TC={TC} K로 고정하고 "
             "부하율과 회전 속도를 탐색합니다.")
    if st.button("최적 운전 조건 찾기"):
        ai, true = find_best_condition(model, TH, TC)
        st.table(pd.DataFrame(
            {
                "AI 추천": [f"{ai['load'] * 100:.0f}%",
                            f"{ai['rpm']:.0f}",
                            f"{ai['simulated'] * 100:.2f}%"],
                "공식상 최적": [f"{true['load'] * 100:.0f}%",
                                f"{true['rpm']:.0f}",
                                f"{true['simulated'] * 100:.2f}%"],
            },
            index=["부하율", "회전 속도 (rpm)", "모의 실제 효율"],
        ))
        st.success(f"AI가 예측한 추천 조건의 효율: "
                   f"{ai['predicted'] * 100:.2f}%")

with tab3:
    show(experiment1(models, TH, load / 100, rpm))
    show(experiment2(models, TH, TC))

with tab4:
    st.table(pd.DataFrame(
        {name: [f"{r['mae'] * 100:.3f}%p", f"{r['r2']:.4f}",
                f"{r['over_carnot']} / {len(r['pred'])}"]
         for name, r in results.items()},
        index=["MAE", "R²", "카르노 효율 초과 예측"],
    ))
    show(importance_chart(results))
    show(experiment3(results))
