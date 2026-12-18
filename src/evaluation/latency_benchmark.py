
"""Benchmark observed prediction latency from model prediction callables."""

import time
from collections.abc import Callable
from typing import Any


class LatencyBenchmark:
    """Measure latency and throughput for an inference function."""

    def __init__(
        self,
        warmup_iterations: int = 5,
        benchmark_iterations: int = 100,
    ) -> None:
        if warmup_iterations < 0:
            raise ValueError("warmup_iterations cannot be negative.")

        if benchmark_iterations < 1:
            raise ValueError("benchmark_iterations must be positive.")

        self.warmup_iterations = warmup_iterations
        self.benchmark_iterations = benchmark_iterations

    def benchmark(
        self,
        predict_function: Callable[[], Any],
    ) -> dict[str, float]:
        for _ in range(self.warmup_iterations):
            predict_function()

        durations_ms: list[float] = []

        for _ in range(self.benchmark_iterations):
            start = time.perf_counter()
            predict_function()
            end = time.perf_counter()

            durations_ms.append((end - start) * 1000)

        durations_ms.sort()
        total_seconds = sum(durations_ms) / 1000

        return {
            "iterations": float(self.benchmark_iterations),
            "mean_latency_ms": float(
                sum(durations_ms) / len(durations_ms)
            ),
            "median_latency_ms": float(
                durations_ms[len(durations_ms) // 2]
            ),
            "p95_latency_ms": float(
                durations_ms[
                    min(
                        len(durations_ms) - 1,
                        int(0.95 * len(durations_ms)),
                    )
                ]
            ),
            "throughput_predictions_per_second": float(
                self.benchmark_iterations / total_seconds
            ) if total_seconds > 0 else 0.0,
        }
