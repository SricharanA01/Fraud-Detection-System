import random
import time
from src.ingestion.message_bus import InMemoryMessageBus, TransactionProducer
from src.features.pipeline import StreamingFeaturePipeline
from src.features.feature_engine import FeatureEngine
from src.store.feature_store import InMemoryOnlineStore, InMemoryOfflineStore
from src.model.fraud_model import FraudModel, _generate_synthetic_sample
from src.drift.detector import DriftDetector
from src.backfill.engine import BackfillEngine
from src.schemas import Transaction


def make_tx(user_id, rng, fraud=False):
    cats = ["grocery", "restaurant", "gas", "retail", "online", "travel", "luxury"]
    if fraud:
        amount = rng.uniform(800, 5000)
        cat = rng.choice(["luxury", "online", "travel"])
    else:
        amount = rng.uniform(5, 300)
        cat = rng.choice(cats)
    return Transaction(
        user_id=user_id, amount=amount,
        latitude=rng.uniform(-90, 90), longitude=rng.uniform(-180, 180),
        device_id=f"device_{rng.randint(1, 5)}", merchant_category=cat,
    )


def sep(label):
    print(f"\n{'─'*60}\n  {label}\n{'─'*60}")


def main():
    rng = random.Random(42)

    sep("Step 1: Training XGBoost on 30,000 synthetic samples")
    model = FraudModel(threshold_block=0.80, threshold_review=0.50)
    print("Training... (~10-20 seconds)")
    metrics = model.train(n_samples=30000)
    print(f"  F1 Score : {metrics['f1']}")
    print(f"  AUC-ROC  : {metrics['auc']}")
    print(f"  Train    : {metrics['n_train']:,}  |  Test: {metrics['n_test']:,}")
    print(f"  Version  : {model.version}")

    sep("Step 2: Initializing streaming infrastructure")
    bus = InMemoryMessageBus(num_partitions=4)
    online_store = InMemoryOnlineStore(num_shards=16)
    offline_store = InMemoryOfflineStore(base_path="./offline_store")
    drift_detector = DriftDetector()
    pipeline = StreamingFeaturePipeline(
        bus=bus, online_store=online_store,
        offline_store=offline_store, num_workers=4
    )
    pipeline.start()
    producer = TransactionProducer(bus)
    print("  Message bus: 4 partitions | Online store: 16 shards | Pipeline: 4 workers")

    sep("Step 3: Publishing 10,000 transactions")
    users = [f"user_{i}" for i in range(500)]
    n_tx = 10000
    start = time.time()
    for i in range(n_tx):
        tx = make_tx(rng.choice(users), rng, fraud=(i < n_tx // 10))
        producer.send(tx)
    elapsed = time.time() - start
    print(f"  Published {n_tx:,} in {elapsed:.2f}s — {n_tx/elapsed:,.0f} events/sec")
    print("  Draining pipeline...")
    deadline = time.time() + 15
    while bus.pending() > 0 and time.time() < deadline:
        time.sleep(0.1)
    print(f"  Processed: {pipeline.stats()['processed']:,} | Online keys: {online_store.stats()['total_keys']:,}")

    sep("Step 4: Sample predictions")
    engine = FeatureEngine()
    tests = [
        ("Normal purchase", make_tx("user_test_1", rng, fraud=False)),
        ("High amount luxury", Transaction(
            user_id="user_test_2", amount=4500, latitude=48.85,
            longitude=2.35, device_id="new_device", merchant_category="luxury"
        )),
        ("Large online tx", Transaction(
            user_id="user_test_3", amount=2800, latitude=35.67,
            longitude=139.65, device_id="unknown", merchant_category="online"
        )),
    ]
    for label, tx in tests:
        fv = engine.compute(tx)
        prob, decision = model.predict(fv)
        print(f"  [{decision.upper():8}] {label} — ${tx.amount:.2f}  prob={prob:.4f}")

    sep("Step 5: Backfill engine")
    backfill_txs = [make_tx(rng.choice(users), rng) for _ in range(5000)]
    result = BackfillEngine(offline_store, max_workers=8, batch_size=500).run(backfill_txs)
    print(f"  Written: {result['written']:,} | Elapsed: {result['elapsed_s']}s | Rate: {result['records_per_sec']:,.0f} rec/sec")

    sep("Step 6: Drift detection across 19 features")
    for _ in range(2000):
        drift_detector.record_reference(_generate_synthetic_sample(rng.random() < 0.1, rng))
    for _ in range(500):
        drift_detector.record_current(_generate_synthetic_sample(rng.random() < 0.25, rng))
    report = drift_detector.compute_drift()
    print(f"  Drift detected: {report['drift_detected']} | Drifted: {report['drifted_features']}")
    print(f"\n  {'Feature':<35} {'PSI':>8}  Status")
    print(f"  {'─'*35} {'─'*8}  {'─'*6}")
    for feat, info in report["per_feature"].items():
        icon = "🔴" if info["status"] == "drift" else ("🟡" if info["status"] == "warning" else "🟢")
        print(f"  {feat:<35} {info['psi']:>8.4f}  {icon} {info['status']}")

    sep("Summary")
    print(f"  F1={metrics['f1']} | AUC={metrics['auc']} | Events={n_tx:,} | Rate={n_tx/elapsed:,.0f}/sec")
    print(f"  Backfill={result['records_per_sec']:,.0f} rec/sec | Drift features={len(report['drifted_features'])}/19")
    pipeline.stop()
    print("\n  Done.")


if __name__ == "__main__":
    main()
