import math
import threading
import time
from collections import defaultdict, deque
from typing import Optional
from src.schemas import Transaction, FeatureVector, MERCHANT_ENCODING, HIGH_RISK_MERCHANTS


class UserState:
    def __init__(self):
        self.tx_history: deque = deque(maxlen=500)
        self.last_lat: Optional[float] = None
        self.last_lon: Optional[float] = None
        self.last_timestamp: Optional[float] = None
        self.last_device: Optional[str] = None
        self.device_counts: dict[str, int] = defaultdict(int)
        self.amount_history: deque = deque(maxlen=200)
        self.lock = threading.Lock()


def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


class FeatureEngine:
    _instance = None
    _instance_lock = threading.Lock()

    def __new__(cls):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._user_states: dict[str, UserState] = defaultdict(UserState)
        self._global_lock = threading.Lock()
        self._initialized = True

    def _get_state(self, user_id: str) -> UserState:
        with self._global_lock:
            return self._user_states[user_id]

    def compute(self, tx: Transaction) -> FeatureVector:
        state = self._get_state(tx.user_id)
        with state.lock:
            now = tx.timestamp
            window_start = now - 3600
            recent = [(ts, amt) for ts, amt in state.tx_history if ts >= window_start]
            tx_count_1h = len(recent) + 1
            recent_amounts = [amt for _, amt in recent]
            tx_amount_sum_1h = sum(recent_amounts) + tx.amount
            tx_amount_mean_1h = tx_amount_sum_1h / tx_count_1h
            tx_amount_max_1h = max(recent_amounts + [tx.amount])
            amount_log = math.log1p(tx.amount)
            all_amounts = list(state.amount_history)
            if len(all_amounts) >= 3:
                mean_a = sum(all_amounts) / len(all_amounts)
                std_a = math.sqrt(sum((x - mean_a)**2 for x in all_amounts) / len(all_amounts))
                amount_zscore = (tx.amount - mean_a) / (std_a + 1e-9)
                user_mean = mean_a
            else:
                amount_zscore = 0.0
                user_mean = tx.amount
            geo_velocity = 0.0
            if state.last_lat is not None and state.last_timestamp is not None:
                dist_km = _haversine_km(state.last_lat, state.last_lon, tx.latitude, tx.longitude)
                elapsed_h = max((now - state.last_timestamp) / 3600, 1e-6)
                geo_velocity = dist_km / elapsed_h
            device_change = 0 if (state.last_device is None or state.last_device == tx.device_id) else 1
            state.device_counts[tx.device_id] += 1
            device_tx_count = state.device_counts[tx.device_id]
            merchant_category_encoded = MERCHANT_ENCODING.get(tx.merchant_category, len(MERCHANT_ENCODING))
            is_high_risk_merchant = int(tx.merchant_category in HIGH_RISK_MERCHANTS)
            import datetime
            dt = datetime.datetime.fromtimestamp(now)
            hour_of_day = dt.hour
            is_weekend = int(dt.weekday() >= 5)
            is_night = int(hour_of_day >= 22 or hour_of_day < 6)
            rapid_succession = 0
            if state.last_timestamp and (now - state.last_timestamp) < 60:
                rapid_succession = 1
            amount_spike = int(tx.amount > 3 * user_mean) if user_mean > 0 else 0
            state.tx_history.append((now, tx.amount))
            state.amount_history.append(tx.amount)
            state.last_lat = tx.latitude
            state.last_lon = tx.longitude
            state.last_timestamp = now
            state.last_device = tx.device_id
        return FeatureVector(
            user_id=tx.user_id, transaction_id=tx.transaction_id, timestamp=now,
            amount=tx.amount, amount_log=amount_log, amount_zscore=amount_zscore,
            tx_count_1h=tx_count_1h, tx_amount_sum_1h=tx_amount_sum_1h,
            tx_amount_mean_1h=tx_amount_mean_1h, tx_amount_max_1h=tx_amount_max_1h,
            latitude=tx.latitude, longitude=tx.longitude, geo_velocity=geo_velocity,
            device_change=device_change, device_tx_count=device_tx_count,
            merchant_category_encoded=merchant_category_encoded,
            is_high_risk_merchant=is_high_risk_merchant, hour_of_day=hour_of_day,
            is_weekend=is_weekend, is_night=is_night, rapid_succession=rapid_succession,
            amount_spike=amount_spike,
        )
