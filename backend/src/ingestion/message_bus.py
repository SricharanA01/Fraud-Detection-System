import queue
import threading
import time
from typing import Callable, List
from src.schemas import Transaction


class InMemoryMessageBus:
    def __init__(self, num_partitions: int = 4, queue_size: int = 10000):
        self.num_partitions = num_partitions
        self.partitions: List[queue.Queue] = [
            queue.Queue(maxsize=queue_size) for _ in range(num_partitions)
        ]
        self._stats = {"published": 0, "consumed": 0}
        self._lock = threading.Lock()

    def publish(self, transaction: Transaction) -> None:
        partition_idx = hash(transaction.user_id) % self.num_partitions
        self.partitions[partition_idx].put(transaction, timeout=1.0)
        with self._lock:
            self._stats["published"] += 1

    def consume(self, partition_idx: int, timeout: float = 0.1) -> Transaction | None:
        try:
            tx = self.partitions[partition_idx].get(timeout=timeout)
            with self._lock:
                self._stats["consumed"] += 1
            return tx
        except queue.Empty:
            return None

    def stats(self) -> dict:
        with self._lock:
            return dict(self._stats)

    def pending(self) -> int:
        return sum(p.qsize() for p in self.partitions)


class TransactionProducer:
    def __init__(self, bus: InMemoryMessageBus):
        self.bus = bus

    def send(self, transaction: Transaction) -> None:
        self.bus.publish(transaction)


class TransactionConsumer:
    def __init__(self, bus: InMemoryMessageBus, partition_idx: int, handler: Callable[[Transaction], None]):
        self.bus = bus
        self.partition_idx = partition_idx
        self.handler = handler
        self._running = False
        self._thread: threading.Thread | None = None
        self.processed = 0

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        while self._running:
            tx = self.bus.consume(self.partition_idx)
            if tx:
                self.handler(tx)
                self.processed += 1
