"""Benchmark tables for bitsqueue-lab (pure standard library).

Run: python3 -m benchmarks.bench
"""

import math
import time
from fractions import Fraction
from itertools import combinations

from bitsqueue.core import (
    adaptive_two_packet_law,
    best_codebook,
    capacity,
    capacity_formula,
    channel_rows,
    coarsen_law,
    count_law,
    departure_law,
    gallager_e0,
    greedy_codebook,
    information_density_moments,
    optimal_output_law,
    queue_observation_law,
    radius_b,
    renyi_capacity,
    renyi_divergence,
    strategy_law,
    unique_rows,
)

P = Fraction(1, 2)


def subset_schedules(H, N):
    return [
        tuple(1 if t in A else 0 for t in range(H))
        for k in range(N + 1)
        for A in combinations(range(H), k)
    ]


def table1_unique_laws():
    print("== 1. Unique departure laws = sum_{k<=N} C(H,k), subset schedules ==")
    for H in (4, 6, 8):
        cells = []
        for N in range(0, H + 1):
            if H <= 6:
                _, rows = channel_rows(H, N, P)
            else:  # subset schedules only; equality checked in tests at H<=6
                rows = [departure_law(s, P) for s in subset_schedules(H, N)]
            uniq, _, _ = unique_rows(rows)
            cells.append(f"N={N}:{len(uniq)}")
        print(f" H={H} " + " ".join(cells))
    print(" burst (2,0,0,0) law == spread (1,1,0,0) law:",
          departure_law((2, 0, 0, 0), P) == departure_law((1, 1, 0, 0), P))


def table2_capacity_saturation():
    print("== 2. Shannon capacity C(H,N) bits (closed form), saturation ==")
    for p in (Fraction(1, 3), P, Fraction(2, 3)):
        b = radius_b(p)
        print(f" p={p} b={b:.6f} r=b/(1+b)={b/(1+b):.6f} "
              f"c_sat/slot={math.log2(1+b):.6f}")
        for H in (6, 12):
            cells = [f"N={N}:{capacity_formula(H, N, p):.4f}"
                     for N in range(0, H + 1)]
            print(f"  H={H} " + " ".join(cells))
    # Asymptotic per-slot rate vs budget rate gamma = N/H, H = 200.
    H = 200
    cells = []
    for gamma in (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0):
        N = int(gamma * H)
        cells.append(f"g={gamma}:{capacity_formula(H, N, P)/H:.4f}")
    print(f" per-slot rate H={H} p=1/2 (sat {math.log2(1.25):.4f}, "
          f"gamma* = r = 0.2): " + " ".join(cells))
    # BA cross-check
    _, rows = channel_rows(6, 3, P)
    uniq, _, _ = unique_rows(rows)
    C, _, it, gap = capacity(uniq)
    print(f" BA check H=6 N=3: {C:.6f} vs formula "
          f"{capacity_formula(6, 3, P):.6f} (iters {it}, KKT gap {gap:.1e})")


def table3_renyi():
    print("== 3. Renyi capacity C_alpha(H=6,N) closed form vs numeric ==")
    _, rows = channel_rows(6, 3, P)
    uniq, _, _ = unique_rows(rows)
    for alpha in (0.5, 1.0, 1.5, 2.0, 3.0, math.inf):
        cells = [f"N={N}:{capacity_formula(6, N, P, alpha):.4f}"
                 for N in (1, 2, 3, 6)]
        numeric = renyi_capacity(uniq, alpha)
        print(f" alpha={alpha} b={radius_b(P, alpha):.6f} " + " ".join(cells)
              + f" | numeric N=3 {numeric:.6f}")
    print(f" Gallager E0(rho=1) numeric {gallager_e0(uniq, 1.0):.6f} "
          f"= C_1/2 formula {capacity_formula(6, 3, P, 0.5):.6f} (cutoff rate)")


def table4_radius_identity():
    print("== 4. Radius identity D_alpha(W_x||Q_N) constant over schedules ==")
    _, rows = channel_rows(6, 3, P)
    for alpha in (0.5, 1.0, 2.0, math.inf):
        Q = optimal_output_law(6, 3, radius_b(P, alpha))
        Ds = [renyi_divergence(r, Q, alpha) for r in rows]
        print(f" alpha={alpha} value={Ds[0]:.6f} spread={max(Ds)-min(Ds):.1e} "
              f"over {len(rows)} schedules")


def table5_optimal_input_output():
    print("== 5. Optimal output Q_N and input distribution (H=6, p=1/2) ==")
    for N in (1, 2, 3):
        Q = optimal_output_law(6, N, Fraction(1, 4))
        marg = sum(pr * bin(y).count("1") for y, pr in Q.items()) / 6
        _, rows = channel_rows(6, N, P)
        uniq, reps, _ = unique_rows(rows)
        scheds, _ = channel_rows(6, N, P)
        C, q, _, _ = capacity(uniq)
        top = sorted(zip(q, [scheds[r] for r in reps]), reverse=True)[:3]
        print(f" N={N} Q_N(0)={float(Q[0]):.4f} marginal={float(marg):.4f} "
              f"C={C:.4f} top q: " +
              ", ".join(f"{s}:{qi:.3f}" for qi, s in top))


def table6_correct_decoding():
    print("== 6. Best correct-decoding probability P_c (H=6, p=1/2) ==")
    print(" (e = exact subset search, g = greedy+swap lower bound)")
    for N in (1, 2, 3, 4, 6):
        _, rows = channel_rows(6, N, P)
        uniq, _, _ = unique_rows(rows)
        cells = []
        for M in (2, 4, 8, 16, 32, 64):
            if M > len(uniq):
                cells.append(f"M={M}:-")
            elif math.comb(len(uniq), M) <= 200000:
                pc, _ = best_codebook(uniq, M)
                cells.append(f"M={M}:{float(pc):.4f}e")
            else:
                pc, _ = greedy_codebook(uniq, M, restarts=1, seed=1)
                cells.append(f"M={M}:{float(pc):.4f}g")
        print(f" N={N} uniq={len(uniq)} " + " ".join(cells))


def table7_feedback():
    print("== 7. Departure feedback (H=6, N=2, p=1/2) ==")
    laws = {frozenset(strategy_law(6, 3, P, 0, tq).items())
            for tq in (1, 2, 3, math.inf)}
    print(f" target-queue strategies N=3: {len(laws)} distinct law(s) "
          f"for target in (1,2,3,inf)")
    _, rows = channel_rows(6, 2, P)
    uniq, _, _ = unique_rows(rows)
    fam = list(uniq)
    for a in range(6):
        for tau in range(6):
            for se in range(6):
                for sl in range(6):
                    fam.append(adaptive_two_packet_law(6, P, a, tau, se, sl))
    fam_uniq, _, _ = unique_rows(fam)
    C, _, _, _ = capacity(fam_uniq)
    print(f" adaptive family: {len(fam_uniq)} laws vs {len(uniq)} no-feedback; "
          f"family capacity {C:.6f} vs no-feedback "
          f"{capacity_formula(6, 2, P):.6f}")
    for M in (4, 8, 16):
        pc_fb, _ = greedy_codebook(fam_uniq, M, restarts=1, seed=5)
        if math.comb(len(uniq), M) <= 200000:
            pc_nf, _ = best_codebook(uniq, M)
            tag = "exact"
        else:
            pc_nf, _ = greedy_codebook(uniq, M, restarts=1, seed=1)
            tag = "greedy"
        print(f" M={M} P_c feedback-family {float(pc_fb):.4f} vs "
              f"no-feedback {float(pc_nf):.4f} ({tag})")


def table8_ablations():
    print("== 8. Observation ablations (H=6, N=3, p=1/2) ==")
    scheds, rows = channel_rows(6, 3, P)
    for name, trans in (
        ("departure pattern (full)", lambda r: r),
        ("block counts size 2", lambda r: coarsen_law(r, 6, 2)),
        ("block counts size 3", lambda r: coarsen_law(r, 6, 3)),
        ("departure count only", count_law),
    ):
        uniq, _, _ = unique_rows([trans(r) for r in rows])
        C, _, _, _ = capacity(uniq)
        print(f" {name}: C={C:.4f} bits")
    uniq, _, _ = unique_rows([queue_observation_law(s, P) for s in scheds])
    C, _, _, _ = capacity(uniq)
    print(f" queue length each slot: C={C:.4f} bits")
    print(f" deterministic service p=1: C=log2(42)={math.log2(42):.4f} bits "
          f"(zero error, pattern = injection subset)")


def table9_dispersion():
    print("== 9. Information-density dispersion at the optimum (H=6) ==")
    for N in (1, 2, 3):
        _, rows = channel_rows(6, N, P)
        uniq, _, _ = unique_rows(rows)
        C, q, _, _ = capacity(uniq)
        mean, var = information_density_moments(q, uniq)
        print(f" N={N} C={mean:.4f} Var={var:.4f} sd={math.sqrt(var):.4f}")
    # Normal approximation vs exact best P_e, N=3.
    _, rows = channel_rows(6, 3, P)
    uniq, _, _ = unique_rows(rows)
    C, q, _, _ = capacity(uniq)
    _, var = information_density_moments(q, uniq)
    for M in (4, 8, 16):
        pc, _ = greedy_codebook(uniq, M, restarts=1, seed=1)
        z = (C - math.log2(M)) / math.sqrt(var)
        approx_pe = 0.5 * math.erfc(z / math.sqrt(2))
        print(f" M={M} exact-ish P_e={1-float(pc):.4f} "
              f"normal-approx P_e={approx_pe:.4f}")


def table10_error_exponent():
    print("== 10. Correct-decoding exponent bound vs P_c (H=6, N=3) ==")
    print(" bound: P_c <= min_{alpha>1} 2^{-((alpha-1)/alpha)(log2 M - C_alpha)}")
    _, rows = channel_rows(6, 3, P)
    uniq, _, _ = unique_rows(rows)
    for M in (4, 8, 16, 32):
        pc, _ = greedy_codebook(uniq, M, restarts=1, seed=1)
        bound = min(
            2 ** (-((a - 1) / a) * (math.log2(M)
                                     - capacity_formula(6, 3, P, a)))
            for a in [1 + i / 20 for i in range(1, 400)]
        )
        print(f" M={M} R={math.log2(M)/6:.3f} bit/slot P_c={float(pc):.4f} "
              f"Renyi bound={bound:.4f}")


def main():
    start = time.time()
    for fn in (
        table1_unique_laws,
        table2_capacity_saturation,
        table3_renyi,
        table4_radius_identity,
        table5_optimal_input_output,
        table6_correct_decoding,
        table7_feedback,
        table8_ablations,
        table9_dispersion,
        table10_error_exponent,
    ):
        fn()
    print(f"total {time.time()-start:.1f}s")


if __name__ == "__main__":
    main()
