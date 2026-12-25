import math
import unittest
from fractions import Fraction
from itertools import combinations

from bitsqueue.core import (
    adaptive_two_packet_law,
    best_codebook,
    capacity,
    capacity_formula,
    channel_rows,
    coarsen_law,
    correct_decoding_probability,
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
    schedules,
    strategy_law,
    total_variation,
    unique_rows,
)

P = Fraction(1, 2)


def subset_schedules(H, N):
    return [
        tuple(1 if t in A else 0 for t in range(H))
        for k in range(N + 1)
        for A in combinations(range(H), k)
    ]


class TestChannelLaw(unittest.TestCase):
    def test_laws_sum_to_one(self):
        for s in schedules(4, 3):
            self.assertEqual(sum(departure_law(s, P).values()), 1)

    def test_empty_schedule_is_silent(self):
        self.assertEqual(departure_law((0, 0, 0), P), {0: Fraction(1)})

    def test_saturated_schedule_is_bernoulli_product(self):
        law = departure_law((4, 0, 0, 0), P)
        for mask, pr in law.items():
            k = bin(mask).count("1")
            self.assertEqual(pr, Fraction(1, 2) ** 4)
            self.assertGreaterEqual(k, 0)

    def test_burst_equals_spread(self):
        self.assertEqual(
            departure_law((2, 0, 0, 0), P), departure_law((1, 1, 0, 0), P))
        self.assertEqual(
            departure_law((0, 0, 3, 0), P), departure_law((0, 0, 1, 1), P))

    def test_unique_laws_are_subset_laws(self):
        for H in (4, 5, 6):
            for N in range(1, H + 1):
                _, rows = channel_rows(H, N, P)
                uniq, _, _ = unique_rows(rows)
                subs = [departure_law(s, P) for s in subset_schedules(H, N)]
                sub_uniq, _, _ = unique_rows(subs)
                self.assertEqual(len(uniq), len(sub_uniq))
                self.assertEqual(
                    len(uniq),
                    sum(math.comb(H, k) for k in range(N + 1)))
                self.assertEqual(
                    {frozenset(r.items()) for r in uniq},
                    {frozenset(r.items()) for r in sub_uniq})

    def test_deterministic_service_zero_error(self):
        # p = 1: departure pattern equals the injection subset exactly.
        for s in subset_schedules(4, 4):
            law = departure_law(s, Fraction(1))
            mask = sum(1 << t for t in range(4) if s[t])
            self.assertEqual(law, {mask: Fraction(1)})


class TestRadiusFormula(unittest.TestCase):
    def test_radius_b_special_values(self):
        self.assertAlmostEqual(radius_b(P, 1.0), 0.25)
        self.assertAlmostEqual(radius_b(P, 2.0), 1 / 3)
        self.assertAlmostEqual(radius_b(P, math.inf), 0.5)
        self.assertAlmostEqual(
            radius_b(P, 0.5), (1 - math.sqrt(0.5)) ** 2 / 0.5)

    def test_capacity_formula_matches_blahut_arimoto(self):
        for p in (Fraction(1, 3), P, Fraction(2, 3)):
            for H, N in ((4, 2), (6, 1), (6, 3)):
                _, rows = channel_rows(H, N, p)
                uniq, _, _ = unique_rows(rows)
                C, _, _, gap = capacity(uniq)
                self.assertLess(gap, 1e-6)
                self.assertAlmostEqual(C, capacity_formula(H, N, p), places=6)

    def test_renyi_formula_matches_mirror_ascent(self):
        _, rows = channel_rows(6, 3, P)
        uniq, _, _ = unique_rows(rows)
        for alpha in (0.5, 2.0, 3.0, math.inf):
            self.assertAlmostEqual(
                renyi_capacity(uniq, alpha),
                capacity_formula(6, 3, P, alpha),
                places=5,
            )

    def test_radius_identity_all_schedules(self):
        # D_alpha(W_x || Q_N) is the same for every schedule x.
        _, rows = channel_rows(6, 3, P)
        for alpha in (0.5, 1.0, 2.0, math.inf):
            Q = optimal_output_law(6, 3, radius_b(P, alpha))
            Ds = [renyi_divergence(r, Q, alpha) for r in rows]
            self.assertLess(max(Ds) - min(Ds), 1e-9)
            self.assertAlmostEqual(
                Ds[0], capacity_formula(6, 3, P, alpha), places=9)

    def test_saturation_at_N_equals_H(self):
        for H in (4, 6, 10):
            self.assertAlmostEqual(
                capacity_formula(H, H, P), capacity_formula(H, H + 5, P))
            self.assertLess(
                capacity_formula(H, H - 1, P), capacity_formula(H, H, P))
        # Saturated capacity is linear in H: H * log2(1 + b).
        self.assertAlmostEqual(
            capacity_formula(10, 10, P), 10 * math.log2(1.25))

    def test_single_packet_formula(self):
        for H in range(2, 11):
            self.assertAlmostEqual(
                2 ** capacity_formula(H, 1, P), 1 + H / 4)

    def test_gallager_e0_is_renyi_half(self):
        _, rows = channel_rows(6, 3, P)
        uniq, _, _ = unique_rows(rows)
        self.assertAlmostEqual(
            gallager_e0(uniq, 1.0), capacity_formula(6, 3, P, 0.5), places=5)

    def test_optimal_output_law_exact(self):
        Q = optimal_output_law(4, 4, Fraction(1, 4))
        # N >= H: Bernoulli(1/5)^4 product law.
        self.assertEqual(Q[0], Fraction(4, 5) ** 4)
        self.assertEqual(sum(Q.values()), 1)
        Q3 = optimal_output_law(6, 3, Fraction(1, 4))
        self.assertTrue(all(bin(y).count("1") <= 3 for y in Q3))
        self.assertEqual(Q3[0], Fraction(4, 15))  # 1 / 3.75


class TestCodebooksAndFeedback(unittest.TestCase):
    def test_correct_decoding_exact_values(self):
        _, rows = channel_rows(6, 1, P)
        uniq, _, _ = unique_rows(rows)
        pc2, _ = best_codebook(uniq, 2)
        pc4, _ = best_codebook(uniq, 4)
        self.assertEqual(pc2, Fraction(127, 128))
        self.assertEqual(pc4, Fraction(13, 16))

    def test_more_budget_helps_high_rate(self):
        pcs = {}
        for N in (2, 3, 6):
            _, rows = channel_rows(6, N, P)
            uniq, _, _ = unique_rows(rows)
            pc, _ = greedy_codebook(uniq, 16, restarts=1, seed=1)
            pcs[N] = pc
        self.assertLess(pcs[2], pcs[3])
        self.assertLessEqual(pcs[3], pcs[6])

    def test_feedback_target_queue_invariance(self):
        # Keeping the queue nonempty until the budget is spent gives the
        # same departure law whatever the target queue length is.
        laws = {
            frozenset(strategy_law(6, 3, P, 0, tq).items())
            for tq in (1, 2, 3, math.inf)
        }
        self.assertEqual(len(laws), 1)

    def test_adaptive_family_capacity_equals_no_feedback(self):
        _, rows = channel_rows(6, 2, P)
        uniq, _, _ = unique_rows(rows)
        fam = list(uniq)
        for a in range(6):
            for tau in range(6):
                for se in range(6):
                    for sl in range(6):
                        fam.append(adaptive_two_packet_law(6, P, a, tau, se, sl))
        fam_uniq, _, _ = unique_rows(fam)
        self.assertGreater(len(fam_uniq), len(uniq))
        C, _, _, _ = capacity(fam_uniq)
        self.assertAlmostEqual(C, capacity_formula(6, 2, P), places=5)

    def test_adaptive_family_improves_finite_codebook(self):
        _, rows = channel_rows(6, 2, P)
        uniq, _, _ = unique_rows(rows)
        pc_nofb, _ = best_codebook(uniq, 4)
        fam = list(uniq)
        for a in range(6):
            for tau in range(6):
                for se in range(6):
                    for sl in range(6):
                        fam.append(adaptive_two_packet_law(6, P, a, tau, se, sl))
        fam_uniq, _, _ = unique_rows(fam)
        pc_fb, _ = greedy_codebook(fam_uniq, 4, restarts=1, seed=5)
        self.assertGreater(pc_fb, pc_nofb)


class TestAblations(unittest.TestCase):
    def test_observation_ablations_ordering(self):
        H, N = 6, 3
        scheds, rows = channel_rows(H, N, P)
        caps = {}
        for name, trans in (
            ("full", lambda r: r),
            ("block2", lambda r: coarsen_law(r, H, 2)),
            ("count", count_law),
        ):
            uniq, _, _ = unique_rows([trans(r) for r in rows])
            caps[name], _, _, _ = capacity(uniq)
        uniq, _, _ = unique_rows(
            [queue_observation_law(s, P) for s in scheds])
        caps["queue"], _, _, _ = capacity(uniq)
        self.assertLess(caps["count"], caps["block2"])
        self.assertLess(caps["block2"], caps["full"])
        self.assertLess(caps["full"], caps["queue"])
        self.assertAlmostEqual(caps["full"], capacity_formula(H, N, P), places=5)

    def test_dispersion_single_packet(self):
        _, rows = channel_rows(6, 1, P)
        uniq, _, _ = unique_rows(rows)
        C, q, _, _ = capacity(uniq)
        mean, var = information_density_moments(q, uniq)
        self.assertAlmostEqual(mean, C, places=5)
        self.assertAlmostEqual(var, 1.2, places=4)

    def test_total_variation_empty_vs_saturated(self):
        empty = departure_law((0,) * 6, P)
        sat = departure_law((6, 0, 0, 0, 0, 0), P)
        self.assertEqual(total_variation(empty, sat), Fraction(63, 64))
        pc = correct_decoding_probability([empty, sat])
        self.assertEqual(pc, Fraction(127, 128))


if __name__ == "__main__":
    unittest.main()
