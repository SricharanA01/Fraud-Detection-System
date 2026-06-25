# Real-Time Fraud Detection System

A streaming ML pipeline for real-time fraud detection, with a dual feature store, XGBoost classifier, and PSI-based drift monitoring.

## Stack
- **Backend:** FastAPI, XGBoost, Python
- **Frontend:** React, TypeScript
- **Feature Store:** Sharded in-memory online store + append-only offline store

## Features
- Real-time ML pipeline processing 1,000+ events/sec
- XGBoost classifier (F1=1.0 on 30k synthetic samples across 3 fraud subtypes)
- PSI-based drift detection across 19 behavioral features
- Backfill engine for retraining workflows
- Live dashboard for testing transactions and viewing model stats

## Running locally

**Backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn src.serving.api:app --host 0.0.0.0 --port 8001
```

**Frontend:**
```bash
cd frontend
npm install
npm start
```
