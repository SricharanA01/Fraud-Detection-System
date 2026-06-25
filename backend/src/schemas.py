from dataclasses import dataclass, field
from typing import Optional
import time
import uuid


@dataclass
class Transaction:
    user_id: str
    amount: float
    latitude: float
    longitude: float
    device_id: str
    merchant_category: str
    timestamp: float = field(default_factory=time.time)
    transaction_id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class FeatureVector:
    user_id: str
    transaction_id: str
    timestamp: float
    amount: float
    amount_log: float
    amount_zscore: float
    tx_count_1h: int
    tx_amount_sum_1h: float
    tx_amount_mean_1h: float
    tx_amount_max_1h: float
    latitude: float
    longitude: float
    geo_velocity: float
    device_change: int
    device_tx_count: int
    merchant_category_encoded: int
    is_high_risk_merchant: int
    hour_of_day: int
    is_weekend: int
    is_night: int
    rapid_succession: int
    amount_spike: int


@dataclass
class PredictionResult:
    request_id: str
    transaction_id: str
    user_id: str
    fraud_probability: float
    decision: str
    model_version: str
    latency_ms: float


MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "gas", "retail", "online",
    "travel", "luxury", "entertainment", "healthcare", "other"
]

HIGH_RISK_MERCHANTS = {"luxury", "online", "travel"}
MERCHANT_ENCODING = {cat: i for i, cat in enumerate(MERCHANT_CATEGORIES)}
