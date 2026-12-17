"""랜덤 포레스트 회귀 학습, 평가, 예측

두 가지 모델을 비교한다.
  AI 단독      : 운전 조건 -> 효율 을 그대로 학습
  물리+AI 결합 : 운전 조건 -> (효율 / 카르노 효율) 을 학습한 뒤
                 카르노 효율을 곱해 효율을 계산
"""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from data_generator import carnot_efficiency, generate_data

FEATURES = ["TH", "TC", "load", "rpm"]


def _carnot(data):
    return carnot_efficiency(data["TH"], data["TC"]).to_numpy()


class PhysicsGuidedForest:
    """카르노 효율(물리) x 손실 비율(AI)"""

    def __init__(self):
        self.forest = RandomForestRegressor(n_estimators=150, random_state=42)

    def fit(self, X, eta):
        self.forest.fit(X, eta / _carnot(X))
        return self

    def predict(self, X):
        return self.forest.predict(X) * _carnot(X)

    @property
    def feature_importances_(self):
        return self.forest.feature_importances_


def train_models():
    df = generate_data()
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df["efficiency"], test_size=0.2, random_state=42
    )
    models = {
        "AI 단독": RandomForestRegressor(n_estimators=150, random_state=42),
        "물리+AI 결합": PhysicsGuidedForest(),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "mae": mean_absolute_error(y_test, pred),
            "r2": r2_score(y_test, pred),
            "y_test": y_test.to_numpy(),
            "pred": pred,
            # 보정하기 전의 예측이 카르노 효율을 넘은 횟수
            "over_carnot": int(np.sum(pred > _carnot(X_test))),
            "importance": dict(zip(FEATURES, model.feature_importances_)),
        }
    return models, results


def predict_efficiency(model, data):
    """예측 후 물리적 상한(카르노 효율의 95%)을 넘지 않게 보정"""
    raw = model.predict(data[FEATURES])
    return np.clip(raw, 0, _carnot(data) * 0.95)


if __name__ == "__main__":
    _, results = train_models()
    for name, r in results.items():
        print(f"[{name}] MAE {r['mae'] * 100:.3f}%p, R2 {r['r2']:.4f}, "
              f"카르노 초과 {r['over_carnot']}/{len(r['pred'])}")
        for key, value in r["importance"].items():
            print(f"    변수 중요도 {key:5s}: {value:.3f}")
