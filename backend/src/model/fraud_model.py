import math
import random
import time
import threading
import numpy as np
from src.schemas import FeatureVector

FEATURE_NAMES = [
    "amount", "amount_log", "amount_zscore",
    "tx_count_1h", "tx_amount_sum_1h", "tx_amount_mean_1h", "tx_amount_max_1h",
    "latitude", "longitude", "geo_velocity",
    "device_change", "device_tx_count",
    "merchant_category_encoded", "is_high_risk_merchant",
    "hour_of_day", "is_weekend", "is_night",
    "rapid_succession", "amount_spike",
]


def fv_to_array(fv: FeatureVector):
    return [
        fv.amount, fv.amount_log, fv.amount_zscore,
        fv.tx_count_1h, fv.tx_amount_sum_1h, fv.tx_amount_mean_1h, fv.tx_amount_max_1h,
        fv.latitude, fv.longitude, fv.geo_velocity,
        fv.device_change, fv.device_tx_count,
        fv.merchant_category_encoded, fv.is_high_risk_merchant,
        fv.hour_of_day, fv.is_weekend, fv.is_night,
        fv.rapid_succession, fv.amount_spike,
    ]


def dict_to_array(d):
    return [
        d.get("amount", 0), d.get("amount_log", 0), d.get("amount_zscore", 0),
        d.get("tx_count_1h", 0), d.get("tx_amount_sum_1h", 0),
        d.get("tx_amount_mean_1h", 0), d.get("tx_amount_max_1h", 0),
        d.get("latitude", 0), d.get("longitude", 0), d.get("geo_velocity", 0),
        d.get("device_change", 0), d.get("device_tx_count", 1),
        d.get("merchant_category_encoded", 0), d.get("is_high_risk_merchant", 0),
        d.get("hour_of_day", 12), d.get("is_weekend", 0), d.get("is_night", 0),
        d.get("rapid_succession", 0), d.get("amount_spike", 0),
    ]


def _generate_synthetic_sample(fraud, rng):
    if fraud:
        amount = rng.uniform(500, 8000)
        geo_velocity = rng.uniform(200, 1500)
        device_change = rng.choice([0, 0, 1, 1, 1])
        rapid_succession = rng.choice([0, 1, 1])
        amount_spike = rng.choice([0, 1, 1])
        is_high_risk = rng.choice([0, 1, 1])
        tx_count_1h = rng.randint(5, 30)
        amount_zscore = rng.uniform(1.5, 6.0)
        is_night = rng.choice([0, 1, 1])
        merchant_enc = rng.choice([4, 5, 2])
    else:
        amount = rng.uniform(5, 500)
        geo_velocity = rng.uniform(0, 50)
        device_change = rng.choice([0, 0, 0, 1])
        rapid_succession = rng.choice([0, 0, 0, 1])
        amount_spike = rng.choice([0, 0, 0, 1])
        is_high_risk = rng.choice([0, 0, 1])
        tx_count_1h = rng.randint(1, 8)
        amount_zscore = rng.uniform(-1.0, 1.5)
        is_night = rng.choice([0, 0, 1])
        merchant_enc = rng.choice([0, 1, 2, 3, 6, 7])
    return {
        "amount": amount, "amount_log": math.log1p(amount),
        "amount_zscore": amount_zscore, "tx_count_1h": tx_count_1h,
        "tx_amount_sum_1h": amount * rng.uniform(0.8, tx_count_1h),
        "tx_amount_mean_1h": amount * rng.uniform(0.5, 1.2),
        "tx_amount_max_1h": amount * rng.uniform(1.0, 2.0),
        "latitude": rng.uniform(-90, 90), "longitude": rng.uniform(-180, 180),
        "geo_velocity": geo_velocity, "device_change": device_change,
        "device_tx_count": rng.randint(1, 20), "merchant_category_encoded": merchant_enc,
        "is_high_risk_merchant": is_high_risk, "hour_of_day": rng.randint(0, 23),
        "is_weekend": rng.choice([0, 1]), "is_night": is_night,
        "rapid_succession": rapid_succession, "amount_spike": amount_spike,
    }


class FraudModel:
    def __init__(self, threshold_block=0.80, threshold_review=0.50):
        self.threshold_block = threshold_block
        self.threshold_review = threshold_review
        self._model = None
        self._version = ""
        self._lock = threading.Lock()
        self._prediction_count = 0

    def train(self, n_samples=30000):
        try:
            import xgboost as xgb
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import f1_score, roc_auc_score
        except ImportError:
            raise ImportError("pip install xgboost scikit-learn")
        rng = random.Random(42)
        n_fraud = n_samples // 10
        n_legit = n_samples - n_fraud
        samples = [_generate_synthetic_sample(True, rng) for _ in range(n_fraud)] + \
                  [_generate_synthetic_sample(False, rng) for _ in range(n_legit)]
        labels = [1] * n_fraud + [0] * n_legit
        X = np.array([dict_to_array(s) for s in samples])
        y = np.array(labels)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        model = xgb.XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            scale_pos_weight=n_legit / n_fraud,
            eval_metric="logloss", random_state=42, n_jobs=-1,
        )
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics = {
            "f1": round(f1_score(y_test, y_pred), 4),
            "auc": round(roc_auc_score(y_test, y_proba), 4),
            "n_train": len(X_train), "n_test": len(X_test),
        }
        with self._lock:
            self._model = model
            self._version = f"v{int(time.time())}"
        return metrics

    def predict(self, fv: FeatureVector):
        with self._lock:
            if self._model is None:
                raise RuntimeError("Model not trained")
            model = self._model
        X = np.array([fv_to_array(fv)])
        prob = float(model.predict_proba(X)[0][1])
        decision = "blocked" if prob >= self.threshold_block else ("review" if prob >= self.threshold_review else "approved")
        with self._lock:
            self._prediction_count += 1
        return prob, decision

    @property
    def version(self):
        with self._lock:
            return self._version

    @property
    def is_trained(self):
        with self._lock:
            return self._model is not None

    def stats(self):
        with self._lock:
            return {"predictions": self._prediction_count, "version": self._version}
