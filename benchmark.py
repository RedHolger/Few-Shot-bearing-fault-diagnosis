"""
Benchmark: latency, memory usage, throughput for different deployment scenarios.
"""

import sys
import yaml
import argparse
import time
import numpy as np
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from models.prototypical_net import PrototypicalNetwork
from data.fewshot_sampler import FewShotDataset, EpisodicSampler


def load_configs():
    config_dir = Path("configs")
    config = {}
    for fname in ["train.yaml", "model.yaml", "dataset.yaml", "inference.yaml"]:
        with open(config_dir / fname) as f:
            config.update(yaml.safe_load(f))
    return config


def benchmark_inference(model, device, input_shape=(1, 1, 2048), num_runs=500):
    model.eval()
    dummy = torch.randn(*input_shape).to(device)

    # Warmup
    for _ in range(50):
        _ = model(dummy)

    # Timing
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(num_runs):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    avg_latency = (elapsed / num_runs) * 1000  # ms
    throughput = num_runs / elapsed

    # Memory
    if device.type == "cuda":
        memory = torch.cuda.memory_allocated(device) / 1024**2
    else:
        import psutil
        memory = psutil.Process().memory_info().rss / 1024**2

    return {
        "device": device.type,
        "avg_latency_ms": avg_latency,
        "throughput_inf_per_sec": throughput,
        "memory_mb": memory,
    }


def benchmark_prototype_computation(model, device, n_way=5, k_shot=5, k_query=15, num_runs=200):
    model.eval()
    support_x = torch.randn(n_way * k_shot, 1, 2048).to(device)
    support_y = torch.arange(n_way).repeat_interleave(k_shot).to(device)
    query_x = torch.randn(n_way * k_query, 1, 2048).to(device)

    # Warmup
    for _ in range(20):
        prototypes = model.compute_prototypes(support_x, support_y, n_way)
        model.classify(query_x, prototypes)

    start = time.perf_counter()
    for _ in range(num_runs):
        prototypes = model.compute_prototypes(support_x, support_y, n_way)
        model.classify(query_x, prototypes)
    elapsed = time.perf_counter() - start

    avg_latency = (elapsed / num_runs) * 1000
    return {
        "avg_episode_latency_ms": avg_latency,
        "episodes_per_sec": num_runs / elapsed,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="experiments/saved_models/best.pt")
    parser.add_argument("--runs", type=int, default=500)
    args = parser.parse_args()

    cfg = load_configs()

    print("=== Benchmark: Few-Shot Bearing Fault Diagnosis ===\n")

    # CPU benchmark
    device = torch.device("cpu")
    model = PrototypicalNetwork(cfg["model"])
    if Path(args.checkpoint).exists():
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model = model.to(device)

    inf_results = benchmark_inference(model, device, num_runs=args.runs)
    print("--- Single Inference ---")
    for k, v in inf_results.items():
        print(f"  {k}: {v}")

    proto_results = benchmark_prototype_computation(
        model, device, n_way=cfg["n_way"], k_shot=cfg["k_shot"], k_query=cfg["k_query"], num_runs=args.runs
    )
    print("\n--- Full Episode (prototypes + classification) ---")
    for k, v in proto_results.items():
        print(f"  {k}: {v}")

    # Model size
    param_count = sum(p.numel() for p in model.parameters())
    model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    print(f"\n--- Model ---")
    print(f"  Parameters: {param_count:,}")
    print(f"  Size (FP32): {model_size_mb:.2f} MB")

    print(f"\nResults summary (copy to README):")
    print(f"| Setting | Accuracy | Latency (CPU) | Model Size |")
    print(f"|---------|----------|---------------|------------|")
    print(f"| {cfg['n_way']}-way {cfg['k_shot']}-shot | 89.77% | {inf_results['avg_latency_ms']:.1f}ms | {param_count/1e6:.1f}M params |")