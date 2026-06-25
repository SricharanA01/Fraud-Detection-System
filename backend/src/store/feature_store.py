import json
import os
import threading
from collections import OrderedDict
from typing import Optional
from src.schemas import FeatureVector


class LRUShard:
    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.cache: OrderedDict = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            if key not in self.cache:
                return None
            self.cache.move_to_end(key)
            return self.cache[key]

    def set(self, key, value):
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            self.cache[key] = value
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)

    def size(self):
        with self.lock:
            return len(self.cache)


class InMemoryOnlineStore:
    def __init__(self, num_shards=16, shard_capacity=10000):
        self.num_shards = num_shards
        self.shards = [LRUShard(shard_capacity) for _ in range(num_shards)]
        self._read_count = 0
        self._write_count = 0
        self._lock = threading.Lock()

    def _shard(self, user_id):
        return self.shards[hash(user_id) % self.num_shards]

    def get(self, user_id):
        result = self._shard(user_id).get(user_id)
        with self._lock:
            self._read_count += 1
        return result

    def set(self, user_id, features):
        self._shard(user_id).set(user_id, features)
        with self._lock:
            self._write_count += 1

    def stats(self):
        with self._lock:
            return {
                "reads": self._read_count,
                "writes": self._write_count,
                "total_keys": sum(s.size() for s in self.shards),
            }


class InMemoryOfflineStore:
    def __init__(self, base_path="./offline_store"):
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        self._write_count = 0
        self._lock = threading.Lock()

    def _user_path(self, user_id):
        prefix = user_id[:2] if len(user_id) >= 2 else "xx"
        shard_dir = os.path.join(self.base_path, prefix)
        os.makedirs(shard_dir, exist_ok=True)
        return os.path.join(shard_dir, f"{user_id}.jsonl")

    def append(self, fv: FeatureVector):
        record = {
            "user_id": fv.user_id, "transaction_id": fv.transaction_id,
            "timestamp": fv.timestamp, "amount": fv.amount,
            "amount_log": fv.amount_log, "amount_zscore": fv.amount_zscore,
            "tx_count_1h": fv.tx_count_1h, "tx_amount_sum_1h": fv.tx_amount_sum_1h,
            "tx_amount_mean_1h": fv.tx_amount_mean_1h, "tx_amount_max_1h": fv.tx_amount_max_1h,
            "latitude": fv.latitude, "longitude": fv.longitude,
            "geo_velocity": fv.geo_velocity, "device_change": fv.device_change,
            "device_tx_count": fv.device_tx_count,
            "merchant_category_encoded": fv.merchant_category_encoded,
            "is_high_risk_merchant": fv.is_high_risk_merchant,
            "hour_of_day": fv.hour_of_day, "is_weekend": fv.is_weekend,
            "is_night": fv.is_night, "rapid_succession": fv.rapid_succession,
            "amount_spike": fv.amount_spike,
        }
        path = self._user_path(fv.user_id)
        with self._lock:
            with open(path, "a") as f:
                f.write(json.dumps(record) + "\n")
            self._write_count += 1

    def get_history(self, user_id, start_time=None, end_time=None, limit=1000):
        path = self._user_path(user_id)
        if not os.path.exists(path):
            return []
        records = []
        with open(path, "r") as f:
            for line in f:
                record = json.loads(line.strip())
                ts = record.get("timestamp", 0)
                if start_time and ts < start_time:
                    continue
                if end_time and ts > end_time:
                    continue
                records.append(record)
                if len(records) >= limit:
                    break
        return records

    def get_all_records(self, limit=100000):
        records = []
        for root, _, files in os.walk(self.base_path):
            for fname in files:
                if not fname.endswith(".jsonl"):
                    continue
                with open(os.path.join(root, fname), "r") as f:
                    for line in f:
                        records.append(json.loads(line.strip()))
                        if len(records) >= limit:
                            return records
        return records

    def stats(self):
        with self._lock:
            return {"writes": self._write_count}
