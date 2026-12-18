
from src.evaluation.latency_benchmark import LatencyBenchmark


def test_latency_benchmark():
    benchmark = LatencyBenchmark(
        warmup_iterations=2,
        benchmark_iterations=10,
    )

    result = benchmark.benchmark(
        lambda: sum(range(100))
    )

    assert result["iterations"] == 10
    assert result["mean_latency_ms"] >= 0
    assert result["median_latency_ms"] >= 0
    assert result["p95_latency_ms"] >= 0
    assert result["throughput_predictions_per_second"] > 0
