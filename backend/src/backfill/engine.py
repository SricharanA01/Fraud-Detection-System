import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.schemas import Transaction
from src.features.feature_engine import FeatureEngine
from src.store.feature_store import InMemoryOfflineStore


class BackfillEngine:
    def __init__(self, offline_store, max_workers=8, batch_size=500):
        self.offline_store = offline_store
        self.max_workers = max_workers
        self.batch_size = batch_size
        self._total_written = 0
        self._lock = threading.Lock()

    def _process_batch(self, batch):
        engine = FeatureEngine()
        written = 0
        for tx in batch:
            fv = engine.compute(tx)
            self.offline_store.append(fv)
            written += 1
        return written

    def run(self, transactions, progress_callback=None):
        total = len(transactions)
        if total == 0:
            return {"total": 0, "written": 0, "elapsed_s": 0, "records_per_sec": 0}
        batches = [transactions[i:i+self.batch_size] for i in range(0, total, self.batch_size)]
        start = time.time()
        written = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {pool.submit(self._process_batch, b): b for b in batches}
            for future in as_completed(futures):
                count = future.result()
                written += count
                with self._lock:
                    self._total_written += count
                if progress_callback:
                    progress_callback(written, total)
        elapsed = time.time() - start
        rps = written / elapsed if elapsed > 0 else 0
        return {
            "total": total, "written": written,
            "elapsed_s": round(elapsed, 2),
            "records_per_sec": round(rps, 0),
        }
