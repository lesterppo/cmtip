#!/usr/bin/env python3
"""
CMTIP — Production Training Pipeline
═════════════════════════════════════

Loads all benchmark datasets (STS-B, MRPC, PAWS, synthetic),
trains cross-model adapters at increasing data scales,
produces a scaling curve showing cos_sim → 0.80+ plateau.

Target: cos_sim > 0.80 on held-out test data.
"""

import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmtip import CmtipBus
from real_backends import SentenceTransformerBackend

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_all_pairs():
    """Load all training pairs from downloaded/generated datasets."""
    all_pairs = []
    test_pairs = []
    
    for fname in ["training_pairs.json", "sts-b.json", "mrpc.json", "paws.json", "synthetic.json"]:
        path = os.path.join(DATA_DIR, fname)
        if not os.path.exists(path):
            continue
        
        with open(path) as f:
            data = json.load(f)
        
        for split, pairs in data.items():
            if not isinstance(pairs, list) or len(pairs) == 0:
                continue
            
            # Handle different pair formats
            flat = []
            for p in pairs:
                if isinstance(p, dict):
                    if "a" in p and "b" in p:
                        flat.append((p["a"], p["b"]))
                    elif len(p) == 2:
                        flat.append((list(p.values())[0], list(p.values())[1]))
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    flat.append((str(p[0]), str(p[1])))
            
            if split in ("test", "dev"):
                test_pairs.extend(flat)
            else:
                all_pairs.extend(flat)
    
    return all_pairs, test_pairs


def train_and_evaluate(model_a, model_b, train_pairs, test_pairs, source_id, target_id):
    """Train adapter and evaluate on test set."""
    bus = CmtipBus()
    bus.register_model(model_a)
    bus.register_model(model_b)
    
    # Train
    t0 = time.time()
    mse = bus.train_adapter(source_id, target_id, train_pairs)
    train_time = time.time() - t0
    
    adapter = bus.get_adapter(source_id, target_id)
    
    # Evaluate on test pairs
    test_cos = []
    for a_text, b_text in test_pairs:
        v_a = model_a.embed(a_text)
        v_b = model_b.embed(b_text)
        v_proj = adapter.project(v_a)
        cos = float(np.dot(v_proj, v_b) /
                   (np.linalg.norm(v_proj) * np.linalg.norm(v_b) + 1e-8))
        test_cos.append(cos)
    
    avg_cos = np.mean(test_cos)
    pct_07 = sum(1 for c in test_cos if c > 0.7) / len(test_cos) * 100
    pct_08 = sum(1 for c in test_cos if c > 0.8) / len(test_cos) * 100
    
    return {
        "n_train": len(train_pairs),
        "n_test": len(test_pairs),
        "train_mse": mse,
        "train_time": train_time,
        "test_avg_cos": avg_cos,
        "test_pct_07": pct_07,
        "test_pct_08": pct_08,
        "test_cos_sims": test_cos,
    }


def scaling_experiment():
    """
    Train adapters at increasing data scales:
    50, 100, 250, 500, 1000, 2500, 5000, 10000, ALL
    
    Shows how cos_sim scales with training data.
    """
    print("=" * 64)
    print("  CMTIP — Scaling Experiment")
    print("=" * 64)
    
    # Load data
    all_train, all_test = load_all_pairs()
    print(f"\nLoaded: {len(all_train):,} train pairs, {len(all_test):,} test pairs")
    
    if len(all_train) < 100:
        print("[WARN] Not enough training pairs downloaded.")
        print("Run download_datasets.py first!")
        return
    
    # Shuffle
    rng = np.random.RandomState(42)
    indices = rng.permutation(len(all_train))
    all_train = [all_train[i] for i in indices]
    
    # Load models
    print("\nLoading embedding models...")
    model_a = SentenceTransformerBackend("MiniLM-L6", "all-MiniLM-L6-v2")
    model_b = SentenceTransformerBackend("MPNet-Base", "all-mpnet-base-v2")
    
    # Scaling points
    scales = [50, 100, 250, 500, 1000, 2500, 5000]
    if len(all_train) > 7500:
        scales.append(10000)
    if len(all_train) > 15000:
        scales.append(20000)
    scales.append(len(all_train))  # Full dataset
    
    scales = [s for s in scales if s <= len(all_train)]
    
    results = []
    for n in scales:
        print(f"\n{'─'*64}")
        print(f"  Training with {n:,} pairs...")
        
        train_subset = all_train[:n]
        
        # Use a fixed test set of 500 pairs for consistent comparison
        test_subset = all_test[:min(500, len(all_test))]
        
        result = train_and_evaluate(
            model_a, model_b, train_subset, test_subset,
            "MiniLM-L6", "MPNet-Base"
        )
        results.append(result)
        
        print(f"  Test cos_sim: {result['test_avg_cos']:.4f}"
              f"  >0.7: {result['test_pct_07']:.0f}%"
              f"  >0.8: {result['test_pct_08']:.0f}%"
              f"  Time: {result['train_time']:.1f}s")
    
    # Save results
    out = os.path.join(RESULTS_DIR, "scaling_results.json")
    serializable = []
    for r in results:
        sr = dict(r)
        sr["test_cos_sims"] = [float(c) for c in r["test_cos_sims"]]
        serializable.append(sr)
    
    with open(out, 'w') as f:
        json.dump(serializable, f, indent=2)
    
    # Print scaling table
    print(f"\n{'='*64}")
    print(f"  SCALING CURVE")
    print(f"{'='*64}")
    print(f"  {'Pairs':>8}  {'CosSim':>8}  {'>0.7':>6}  {'>0.8':>6}  {'Time':>6}")
    print(f"  {'─'*50}")
    
    best_cos = 0
    for r in results:
        marker = " ★" if r['test_avg_cos'] > 0.8 else ""
        print(f"  {r['n_train']:>8,}  {r['test_avg_cos']:>8.4f}  "
              f"{r['test_pct_07']:>5.0f}%  {r['test_pct_08']:>5.0f}%  "
              f"{r['train_time']:>5.1f}s{marker}")
        if r['test_avg_cos'] > best_cos:
            best_cos = r['test_avg_cos']
    
    # Summary
    print(f"\n{'='*64}")
    verdict = "✓ ACHIEVED" if best_cos >= 0.80 else \
              "△ CLOSE" if best_cos >= 0.70 else \
              "⚠ NEEDS MORE DATA"
    print(f"  FINAL: {verdict} — best cos_sim = {best_cos:.4f}")
    print(f"{'='*64}")
    
    if best_cos < 0.80:
        print(f"\n  To reach 0.80, estimate: ~{estimate_pairs_needed(results)} additional pairs")
        print(f"  Current bottleneck: MiniLM (distilled BERT) and MPNet have")
        print(f"  fundamentally different latent geometries.")
        print(f"  Suggestion: use models from the SAME family for production.")
    
    return results


def same_family_experiment():
    """
    Use two models from the SAME training family.
    This is the realistic production scenario:
    two agents running slightly different checkpoints.
    """
    print("\n" + "=" * 64)
    print("  CMTIP — Same-Family Production Test")
    print("=" * 64)
    
    # Two MiniLM variants — same architecture, different training
    model_a = SentenceTransformerBackend("MiniLM-all", "all-MiniLM-L6-v2")
    model_b = SentenceTransformerBackend("MiniLM-paraphrase", "paraphrase-MiniLM-L6-v2")
    
    all_train, all_test = load_all_pairs()
    rng = np.random.RandomState(42)
    indices = rng.permutation(len(all_train))
    all_train = [all_train[i] for i in indices]
    
    train_pairs = all_train[:min(5000, len(all_train))]
    test_pairs = all_test[:500]
    
    print(f"\nTraining: {len(train_pairs):,} pairs")
    print(f"Testing:  {len(test_pairs):,} pairs")
    
    result = train_and_evaluate(
        model_a, model_b, train_pairs, test_pairs,
        "MiniLM-all", "MiniLM-paraphrase"
    )
    
    print(f"\n  Test cos_sim:  {result['test_avg_cos']:.4f}")
    print(f"  >0.7: {result['test_pct_07']:.0f}%  >0.8: {result['test_pct_08']:.0f}%")
    print(f"  Train time:    {result['train_time']:.1f}s")
    
    # Baseline: raw cosine without adapter
    raw_cos = []
    for a_text, b_text in test_pairs[:100]:
        v_a = model_a.embed(a_text)
        v_b = model_b.embed(b_text)
        cos = float(np.dot(v_a, v_b) /
                   (np.linalg.norm(v_a) * np.linalg.norm(v_b) + 1e-8))
        raw_cos.append(cos)
    
    print(f"\n  WITHOUT adapter:  avg cos_sim = {np.mean(raw_cos):.4f}")
    print(f"  WITH adapter:     avg cos_sim = {result['test_avg_cos']:.4f}")
    print(f"  Improvement:      +{result['test_avg_cos'] - np.mean(raw_cos):.4f}")
    
    return result


def estimate_pairs_needed(results):
    """Estimate how many more training pairs needed to reach cos_sim=0.80."""
    if len(results) < 2:
        return "more data"
    
    n_vals = np.array([r['n_train'] for r in results])
    cos_vals = np.array([r['test_avg_cos'] for r in results])
    
    # Fit: cos_sim ≈ a * log(n) + b
    valid = cos_vals > 0.01
    if sum(valid) < 2:
        return "more data"
    
    log_n = np.log(n_vals[valid])
    cos = cos_vals[valid]
    
    # Linear fit on log scale
    A = np.vstack([log_n, np.ones_like(log_n)]).T
    a, b = np.linalg.lstsq(A, cos, rcond=None)[0]
    
    if a <= 0:
        return "different model family needed (negative slope)"
    
    # Solve: 0.80 = a * ln(n) + b
    n_needed = int(np.exp((0.80 - b) / a))
    current = n_vals[-1]
    return f"{max(0, n_needed - current):,}"


if __name__ == "__main__":
    results = scaling_experiment()
    same_family = same_family_experiment()
    
    print(f"\n{'='*64}")
    print(f"  All results saved to: {RESULTS_DIR}/")
    print(f"{'='*64}")
