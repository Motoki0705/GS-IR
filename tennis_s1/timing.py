"""Steady wall-time summaries excluding per-stage setup."""

from collections import defaultdict
from time import perf_counter

import numpy as np
import torch


class Timings:
    def __init__(self, enabled):
        self.enabled = enabled
        self.samples = defaultdict(list)

    def start(self):
        if self.enabled:
            torch.cuda.synchronize()
            return perf_counter()
        return None

    def stop(self, start, group, gaussians):
        if start is not None:
            torch.cuda.synchronize()
            self.samples[group].append((perf_counter() - start, gaussians))

    def summary(self):
        result = {}
        for group, values in self.samples.items():
            wall, gaussians = zip(*values)
            result[group] = {
                "count": len(wall),
                "wall_s_total": sum(wall),
                **dict(zip(("p10_s", "p50_s", "p90_s"), np.quantile(wall, [0.1, 0.5, 0.9]).tolist())),
                "gaussians_min": min(gaussians),
                "gaussians_p50": float(np.median(gaussians)),
                "gaussians_max": max(gaussians),
            }
        return result
