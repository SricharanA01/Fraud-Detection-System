import threading
from src.ingestion.message_bus import InMemoryMessageBus, TransactionConsumer
from src.features.feature_engine import FeatureEngine
from src.store.feature_store import InMemoryOnlineStore, InMemoryOfflineStore
from src.schemas import Transaction


class StreamingFeaturePipeline:
    def __init__(self, bus, online_store, offline_store, num_workers=4):
        self.bus = bus
        self.online_store = online_store
        self.offline_store = offline_store
        self.engine = FeatureEngine()
        self.num_workers = num_workers
        self.consumers = []
        self._processed = 0
        self._lock = threading.Lock()

    def _handle(self, tx: Transaction) -> None:
        fv = self.engine.compute(tx)
        self.online_store.set(tx.user_id, {
            "tx_count_1h": fv.tx_count_1h,
            "tx_amount_sum_1h": fv.tx_amount_sum_1h,
            "tx_amount_mean_1h": fv.tx_amount_mean_1h,
            "tx_amount_max_1h": fv.tx_amount_max_1h,
            "geo_velocity": fv.geo_velocity,
            "device_change": fv.device_change,
            "amount_zscore": fv.amount_zscore,
            "rapid_succession": fv.rapid_succession,
            "amount_spike": fv.amount_spike,
            "updated_at": fv.timestamp,
        })
        self.offline_store.append(fv)
        with self._lock:
            self._processed += 1

    def start(self):
        for i in range(self.num_workers):
            consumer = TransactionConsumer(self.bus, i % self.bus.num_partitions, self._handle)
            consumer.start()
            self.consumers.append(consumer)

    def stop(self):
        for c in self.consumers:
            c.stop()

    def stats(self):
        with self._lock:
            return {"processed": self._processed}
