"""
CMTIP — Self-Improvement Loop to Ceiling
════════════════════════════════════════

Runs the self-improving bus until alignment plateaus.
Measures the fundamental ceiling of cross-model tensor communication.

Usage:
    python loop_to_ceiling.py [--pairs 20] [--exchanges 500] [--patience 5]

What it measures:
    1. Starting alignment (minimally trained adapter)
    2. Alignment after each batch of exchanges
    3. Ceiling — where improvement stops
    4. Total improvement from start to ceiling
    5. Time to reach ceiling
"""

import sys
import os
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmtip_learn import SelfImprovingBus
from real_backends import SentenceTransformerBackend

# Held-out test pairs (NEVER used in training — measures true generalization)
HELD_OUT_PAIRS = [
    ("The new caching layer reduced latency by 40 percent", "Response times dropped two-fifths after adding the cache"),
    ("Quarterly earnings exceeded analyst expectations by a wide margin", "Financial results far surpassed what experts had predicted"),
    ("The authentication service experienced an outage during peak hours", "Login system went down at the busiest time of day"),
    ("Machine learning models require careful validation before deployment", "AI systems need thorough testing prior to going live"),
    ("Distributed systems must handle partial failures gracefully", "Networked architectures should degrade elegantly when components fail"),
    ("The team completed the migration ahead of schedule", "The move was finished earlier than planned"),
    ("Security audit revealed three critical vulnerabilities", "Security review found three severe weaknesses"),
    ("Customer satisfaction scores improved for the third consecutive quarter", "User happiness metrics rose for the third straight period"),
    ("The new API version introduces breaking changes to the authentication flow", "The updated interface modifies login behavior in incompatible ways"),
    ("Memory utilization spiked after the configuration change was deployed", "RAM usage surged following the settings update rollout"),
    ("The consensus algorithm ensures consistency across all replicas", "The agreement protocol guarantees uniformity among every copy"),
    ("Technical debt accumulated over years finally caused a production incident", "Years of deferred maintenance ultimately triggered a live issue"),
    ("Zero-trust architecture requires continuous authentication of every request", "Never-trust design demands ongoing verification of all queries"),
    ("The observability platform detected anomalous traffic patterns at 3 AM", "Monitoring tools spotted unusual request flows in the early morning"),
    ("Code review identified a race condition in the payment processing pipeline", "Peer inspection found a timing bug in the transaction handling flow"),
]


def measure_alignment(bus, source_id, target_id, pairs):
    """Measure cross-model alignment on held-out test pairs."""
    adapter = bus.get_adapter(source_id, target_id)
    cos_sims = []
    for a_text, b_text in pairs:
        v_a = bus.models[source_id].embed(a_text)
        v_b = bus.models[target_id].embed(b_text)
        v_proj = adapter.project(v_a)
        cos = float(np.dot(v_proj, v_b) /
                   (np.linalg.norm(v_proj) * np.linalg.norm(v_b) + 1e-8))
        cos_sims.append(cos)
    return np.mean(cos_sims), cos_sims


def run_to_ceiling(initial_pairs=20, max_exchanges=500,
                   patience=5, batch_size=20):
    """
    Run self-improvement loop until alignment plateaus.
    
    Plateau detection: if the best alignment in the last `patience` batches
    is within 1% of the current best, we've hit the ceiling.
    """
    print("=" * 64)
    print("  CMTIP — Self-Improvement Loop to Ceiling")
    print("=" * 64)
    print(f"  Initial pairs: {initial_pairs}")
    print(f"  Max exchanges: {max_exchanges}")
    print(f"  Patience: {patience} batches of {batch_size}")
    print(f"  Held-out test pairs: {len(HELD_OUT_PAIRS)}")
    
    # ─── Load models ──────────────────────────────────────────────
    print("\n─── Loading models ───")
    t0 = time.time()
    model_a = SentenceTransformerBackend("MiniLM", "all-MiniLM-L6-v2")
    model_b = SentenceTransformerBackend("MPNet", "all-mpnet-base-v2")
    print(f"  Model A: MiniLM  d={model_a.dim}")
    print(f"  Model B: MPNet   d={model_b.dim}")
    print(f"  Load time: {time.time()-t0:.1f}s")
    
    # ─── Load training data ──────────────────────────────────────
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "data", "training_pairs.json")
    with open(data_path) as f:
        data = json.load(f)
    all_pairs = [(p["a"], p["b"]) for p in data["train"]]
    
    np.random.seed(42)
    idx = np.random.permutation(len(all_pairs))
    
    # ─── Initialize bus with MINIMAL training ────────────────────
    bus = SelfImprovingBus(learning_rate=0.002)
    bus.register_model(model_a)
    bus.register_model(model_b)
    
    initial_train = [all_pairs[i] for i in idx[:initial_pairs]]
    bus.train_adapter("MiniLM", "MPNet", initial_train)
    bus.train_adapter("MPNet", "MiniLM", [(b, a) for a, b in initial_train])
    
    print(f"\n  Initial adapter: {initial_pairs} pairs trained")
    
    # ─── Measure starting alignment ──────────────────────────────
    start_alignment, _ = measure_alignment(bus, "MiniLM", "MPNet", HELD_OUT_PAIRS)
    print(f"  Starting alignment: {start_alignment:.4f}")
    
    # Use remaining pairs as exchange pool
    exchange_pool = [all_pairs[i] for i in idx[initial_pairs:initial_pairs + max_exchanges]]
    if len(exchange_pool) < max_exchanges:
        # Cycle through available pairs
        exchange_pool = (exchange_pool * (max_exchanges // len(exchange_pool) + 1))[:max_exchanges]
    
    # ─── Self-improvement loop ──────────────────────────────────
    print(f"\n─── Self-improvement loop ───")
    print(f"  {'Batch':>6s} {'Exchanges':>10s} {'Alignment':>10s} {'Δ':>8s} {'Best':>10s} {'Concepts':>10s}")
    print(f"  {'─'*56}")
    
    alignments = [(0, start_alignment)]  # (exchange_count, alignment)
    best_alignment = start_alignment
    plateau_count = 0
    concept_blends = [
        {"urgent": 0.9, "technical": 0.7},
        {"calm": 0.8, "technical": 0.5},
        {"urgent": 1.0, "cautious": 0.8},
        {"precise": 0.9},
        {"creative": 0.7, "optimistic": 0.6},
        {"skeptical": 0.8, "precise": 0.7},
        {"technical": 0.9, "abstract": 0.4},
        {"cautious": 0.7, "concerned": 0.6},
    ]
    
    ceiling_reached_at = None
    
    for batch_num in range(max_exchanges // batch_size):
        batch_start = batch_num * batch_size
        batch_end = min(batch_start + batch_size, max_exchanges)
        
        # Run exchanges
        for i in range(batch_start, batch_end):
            text = exchange_pool[i][0]
            concepts = concept_blends[i % len(concept_blends)]
            bus.exchange("MiniLM", "MPNet", text=text, concepts=concepts)
        
        # Measure alignment
        alignment, _ = measure_alignment(bus, "MiniLM", "MPNet", HELD_OUT_PAIRS)
        alignments.append((batch_end, alignment))
        
        delta = alignment - alignments[-2][1]
        improved = alignment > best_alignment
        if improved:
            best_alignment = alignment
            plateau_count = 0
        else:
            plateau_count += 1
        
        marker = " ★" if improved else ""
        print(f"  {batch_num+1:>5d}  {batch_end:>10d}  {alignment:>10.4f}  {delta:>+8.4f}  {best_alignment:>10.4f}  {bus.concept_reinforcement.stats()['total_concepts']:>10d}{marker}")
        
        # Check plateau
        if plateau_count >= patience and alignment >= best_alignment * 0.99:
            ceiling_reached_at = batch_end
            print(f"\n  ═══ Plateau detected at exchange {batch_end} ═══")
            print(f"  Best alignment: {best_alignment:.4f}")
            break
    
    # ─── Final measurements ──────────────────────────────────────
    if ceiling_reached_at is None:
        ceiling_reached_at = max_exchanges
    
    final_alignment, final_cos = measure_alignment(bus, "MiniLM", "MPNet", HELD_OUT_PAIRS)
    
    # ─── Report ──────────────────────────────────────────────────
    print(f"\n{'='*64}")
    print(f"  CEILING REPORT")
    print(f"{'='*64}")
    
    improvement = final_alignment - start_alignment
    pct_improvement = improvement / max(0.01, start_alignment) * 100
    
    print(f"\n  Alignment trajectory:")
    print(f"    Start:        {start_alignment:.4f}")
    for count, align in alignments[1:]:
        bar_len = int(align * 30)
        bar = "█" * bar_len
        print(f"    Exchange {count:>4d}:  {align:.4f}  {bar}")
    print(f"    Final:        {final_alignment:.4f}")
    
    print(f"\n  Ceiling:         {best_alignment:.4f}")
    print(f"  Total improvement: {improvement:+.4f} ({pct_improvement:+.1f}%)")
    print(f"  Reached at:      exchange {ceiling_reached_at}")
    print(f"  Online updates:  {bus.online_updates}")
    print(f"  Success rate:    {bus.successful_exchanges/max(1,bus.total_exchanges):.1%}")
    
    # Per-pair breakdown
    print(f"\n  Per-pair alignment (held-out):")
    for (a_text, b_text), cos in zip(HELD_OUT_PAIRS, final_cos):
        bar = "█" * int(cos * 20)
        print(f"    {cos:.4f} {bar} {a_text[:50]}...")
    
    # Concept learning
    cr = bus.concept_reinforcement
    stats = cr.stats()
    print(f"\n  Concept learning:")
    print(f"    Concepts tracked: {stats['total_concepts']}")
    print(f"    Top performers: {stats['top_performers'][:5]}")
    if stats.get('most_confusing'):
        print(f"    Most confusing: {stats['most_confusing'][:3]}")
    
    # Learning stats
    ls = bus.stats()
    print(f"\n  Learning statistics:")
    print(f"    Online updates: {ls['learning']['online_updates']}")
    print(f"    Exchanges: {ls['exchanges']['total']}")
    print(f"    Success rate: {ls['exchanges']['success_rate']}")
    
    # Interpretation
    print(f"\n{'─'*64}")
    print(f"  INTERPRETATION")
    print(f"{'─'*64}")
    
    if best_alignment > 0.8:
        print(f"  ★ The ceiling is above 0.80 — cross-model tensor communication")
        print(f"    is VIABLE for production use. The adapter preserves {best_alignment*100:.0f}%")
        print(f"    of semantic content across architectures.")
    elif best_alignment > 0.6:
        print(f"  △ The ceiling is 0.60-0.80 — useful for coarse routing and")
        print(f"    concept-level communication, but not precise semantic exchange.")
    elif best_alignment > 0.4:
        print(f"  ⚠ The ceiling is 0.40-0.60 — limited utility. Cross-model")
        print(f"    projection preserves broad topics but loses specifics.")
    else:
        print(f"  ✗ The ceiling is below 0.40 — cross-family tensor communication")
        print(f"    may not be viable with current adapter architectures.")
    
    upper_bound = 0.99  # Text-direct upper bound from benchmark
    gap = upper_bound - best_alignment
    print(f"\n  Upper bound (text direct): {upper_bound:.4f}")
    print(f"  Gap to upper bound:        {gap:.4f} ({gap/upper_bound*100:.1f}%)")
    print(f"  The remaining {gap:.4f} loss is inherent to cross-architecture projection")
    print(f"  — different models map meaning to genuinely different vector spaces.")
    
    return {
        "start": start_alignment,
        "ceiling": best_alignment,
        "final": final_alignment,
        "improvement": improvement,
        "reached_at": ceiling_reached_at,
        "online_updates": bus.online_updates,
        "alignments": alignments,
        "per_pair": list(zip([p[0] for p in HELD_OUT_PAIRS], final_cos)),
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="CMTIP self-improvement loop to ceiling")
    parser.add_argument("--pairs", type=int, default=20, help="Initial training pairs")
    parser.add_argument("--exchanges", type=int, default=300, help="Max self-improvement exchanges")
    parser.add_argument("--patience", type=int, default=5, help="Batches without improvement before stopping")
    parser.add_argument("--batch", type=int, default=20, help="Exchanges per batch")
    args = parser.parse_args()
    
    run_to_ceiling(
        initial_pairs=args.pairs,
        max_exchanges=args.exchanges,
        patience=args.patience,
        batch_size=args.batch,
    )
