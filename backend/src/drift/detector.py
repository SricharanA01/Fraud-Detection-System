import math
import threading
from collections import deque
from typing import Optional
from src.model.fraud_model import FEATURE_NAMES, dict_to_array

PSI_THRESHOLD = 0.20
BINS = 10


def _compute_psi(reference, current, bins=BINS):
    if not reference or not current:
        return 0.0
    min_val = min(min(reference), min(current))
    max_val = max(max(reference), max(current))
    if min_val == max_val:
        return 0.0
    def bucket(vals):
        counts = [0] * bins
        for v in vals:
            idx = min(int((v - min_val) / (max_val - min_val) * bins), bins - 1)
            counts[idx] += 1
        total = len(vals)
        return [max(c / total, 1e-6) for c in counts]
    ref_pct = bucket(reference)
    cur_pct = bucket(current)
    return sum((cur - ref) * math.log(cur / ref) for ref, cur in zip(ref_pct, cur_pct))


class DriftDetector:
    def __init__(self, reference_size=5000, current_size=1000):
        self._reference = {f: deque(maxlen=reference_size) for f in FEATURE_NAMES}
        self._current = {f: deque(maxlen=current_size) for f in FEATURE_NAMES}
        self._lock = threading.Lock()
        self._last_report = None
        self._check_count = 0

    def record_reference(self, feature_dict):
        values = dict_to_array(feature_dict)
        with self._lock:
            for name, val in zip(FEATURE_NAMES, values):
                self._reference[name].append(val)

    def record_current(self, feature_dict):
        values = dict_to_array(feature_dict)
        with self._lock:
            for name, val in zip(FEATURE_NAMES, values):
                self._current[name].append(val)

    def compute_drift(self):
        with self._lock:
            ref_snap = {f: list(self._reference[f]) for f in FEATURE_NAMES}
            cur_snap = {f: list(self._current[f]) for f in FEATURE_NAMES}
            self._check_count += 1
        results = {}
        drifted = []
        for feature in FEATURE_NAMES:
            psi = _compute_psi(ref_snap[feature], cur_snap[feature])
            status = "drift" if psi > PSI_THRESHOLD else ("warning" if psi > 0.10 else "ok")
            results[feature] = {"psi": round(psi, 4), "status": status}
            if status == "drift":
                drifted.append(feature)
        report = {
            "check_count": self._check_count,
            "features_checked": len(FEATURE_NAMES),
            "drifted_features": drifted,
            "drift_detected": len(drifted) > 0,
            "per_feature": results,
        }
        with self._lock:
            self._last_report = report
        return report
