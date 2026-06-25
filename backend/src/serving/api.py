import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from src.schemas import Transaction
from src.features.feature_engine import FeatureEngine
from src.model.fraud_model import FraudModel
from src.store.feature_store import InMemoryOnlineStore, InMemoryOfflineStore
from src.drift.detector import DriftDetector


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Training model on startup...")
    app.state.model = FraudModel(threshold_block=0.80, threshold_review=0.50)
    app.state.model.train(n_samples=30000)
    app.state.engine = FeatureEngine()
    app.state.online_store = InMemoryOnlineStore()
    app.state.offline_store = InMemoryOfflineStore()
    app.state.drift = DriftDetector()
    print(f"Model ready: {app.state.model.version}")
    yield


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001", "http://localhost:3002"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    user_id: str
    amount: float
    latitude: float
    longitude: float
    device_id: str
    merchant_category: str


class PredictResponse(BaseModel):
    request_id: str
    transaction_id: str
    user_id: str
    fraud_probability: float
    decision: str
    model_version: str
    latency_ms: float


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    start = time.time()
    model: FraudModel = app.state.model
    engine: FeatureEngine = app.state.engine
    drift: DriftDetector = app.state.drift
    if not model.is_trained:
        raise HTTPException(status_code=503, detail="Model not ready")
    tx = Transaction(
        user_id=req.user_id, amount=req.amount,
        latitude=req.latitude, longitude=req.longitude,
        device_id=req.device_id, merchant_category=req.merchant_category,
    )
    fv = engine.compute(tx)
    prob, decision = model.predict(fv)
    drift.record_current({
        "amount": fv.amount, "amount_log": fv.amount_log,
        "amount_zscore": fv.amount_zscore, "tx_count_1h": fv.tx_count_1h,
        "tx_amount_sum_1h": fv.tx_amount_sum_1h, "tx_amount_mean_1h": fv.tx_amount_mean_1h,
        "tx_amount_max_1h": fv.tx_amount_max_1h, "latitude": fv.latitude,
        "longitude": fv.longitude, "geo_velocity": fv.geo_velocity,
        "device_change": fv.device_change, "device_tx_count": fv.device_tx_count,
        "merchant_category_encoded": fv.merchant_category_encoded,
        "is_high_risk_merchant": fv.is_high_risk_merchant,
        "hour_of_day": fv.hour_of_day, "is_weekend": fv.is_weekend,
        "is_night": fv.is_night, "rapid_succession": fv.rapid_succession,
        "amount_spike": fv.amount_spike,
    })
    latency_ms = (time.time() - start) * 1000
    return PredictResponse(
        request_id=str(uuid.uuid4()),
        transaction_id=tx.transaction_id,
        user_id=tx.user_id,
        fraud_probability=round(prob, 4),
        decision=decision,
        model_version=model.version,
        latency_ms=round(latency_ms, 2),
    )


@app.get("/health")
async def health():
    model: FraudModel = app.state.model
    return {"status": "ok", "model_ready": model.is_trained, "version": model.version}


@app.get("/drift")
async def drift_report():
    drift: DriftDetector = app.state.drift
    return drift.compute_drift()


@app.get("/stats")
async def stats():
    model: FraudModel = app.state.model
    online: InMemoryOnlineStore = app.state.online_store
    offline: InMemoryOfflineStore = app.state.offline_store
    return {
        "model": model.stats(),
        "online_store": online.stats(),
        "offline_store": offline.stats(),
    }