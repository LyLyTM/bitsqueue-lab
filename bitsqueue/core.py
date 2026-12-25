"""Discrete-time analogue of the packet-budget timing channel.

Model (lab's own discretisation of the channel in arXiv:2612.40354):
time is cut into ``H`` slots.  In each slot the transmitter may inject
any number of identical packets, at most ``N`` in total over the whole
horizon.  After the injections of a slot, if the queue is nonempty one
packet departs with probability ``p`` (geometric service, the discrete
analogue of exponential service) and stays otherwise.  The receiver
observes only the departure pattern: a bitmask of length ``H`` saying
in which slots a departure occurred, up to the deadline ``H``.

Everything distributional is exact (``Fraction``); capacities and
exponents are computed numerically from the exact channel matrix by
Blahut-Arimoto / exponentiated-gradient iterations whose convergence is
checked against the KKT conditions.
"""

from fractions import Fraction
from itertools import combinations
import math

__all__ = [
    "schedules",
    "departure_law",
    "channel_rows",
    "unique_rows",
    "mutual_information",
    "capacity",
    "renyi_capacity",
    "gallager_e0",
    "correct_decoding_probability",
    "best_codebook",
    "greedy_codebook",
    "strategy_law",
    "coarsen_law",
    "count_law",
    "queue_observation_law",
    "bernoulli_product_law",
    "kl_divergence",
    "total_variation",
    "bhattacharyya",
    "information_density_moments",
    "radius_b",
    "capacity_formula",
    "optimal_output_law",
    "renyi_divergence",
    "adaptive_two_packet_law",
]


# ----------------------------------------------------------------------
# Channel law
# ----------------------------------------------------------------------

def schedules(H, N):
    """All injection schedules: tuples of length H of nonnegative ints
    with sum <= N (counts of packets injected per slot)."""
    out = []

    def rec(slot, left, cur):
        if slot == H:
            out.append(tuple(cur))
            return
        for c in range(left + 1):
            cur.append(c)
            rec(slot + 1, left - c, cur)
            cur.pop()

    rec(0, N, [])
    return out


def departure_law(schedule, p):
    """Exact law of the departure bitmask for one schedule.

    ``p`` is a Fraction.  Returns dict {mask: Fraction}.
    Slot order: injections first, then one geometric service attempt.
    """
    dist = {(0, 0): Fraction(1)}
    for t, inj in enumerate(schedule):
        nd = {}
        for (q, mask), pr in dist.items():
            q += inj
            if q == 0:
                key = (0, mask)
                nd[key] = nd.get(key, Fraction(0)) + pr
            else:
                key = (q - 1, mask | (1 << t))
                nd[key] = nd.get(key, Fraction(0)) + pr * p
                key = (q, mask)
                nd[key] = nd.get(key, Fraction(0)) + pr * (1 - p)
        dist = nd
    out = {}
    for (_, mask), pr in dist.items():
        if pr:
            out[mask] = out.get(mask, Fraction(0)) + pr
    return out


def channel_rows(H, N, p):
    """(schedules, rows) with rows[i] = {mask: Fraction} exact law."""
    scheds = schedules(H, N)
    return scheds, [departure_law(s, p) for s in scheds]


def unique_rows(rows):
    """Deduplicate identical channel rows.

    Many schedules induce exactly the same departure law (e.g. packets
    injected beyond what the remaining slots can ever serve).  Returns
    (unique_rows, representative_indices, multiplicities).  Capacity,
    Renyi capacity and E0 are unchanged by deduplication; codebook
    search over unique rows is without loss for P_c.
    """
    seen = {}
    uniq, reps, mult = [], [], []
    for i, row in enumerate(rows):
        key = frozenset(row.items())
        if key in seen:
            mult[seen[key]] += 1
        else:
            seen[key] = len(uniq)
            uniq.append(row)
            reps.append(i)
            mult.append(1)
    return uniq, reps, mult


# ----------------------------------------------------------------------
# Mutual information and Shannon capacity (Blahut-Arimoto, sparse)
# ----------------------------------------------------------------------

def _float_rows(rows):
    return [{y: float(w) for y, w in row.items()} for row in rows]


def mutual_information(q, rows):
    """I(X;Y) in bits for input distribution q over sparse float rows."""
    py = {}
    for qi, row in zip(q, rows):
        if qi == 0:
            continue
        for y, w in row.items():
            py[y] = py.get(y, 0.0) + qi * w
    total = 0.0
    for qi, row in zip(q, rows):
        if qi == 0:
            continue
        for y, w in row.items():
            total += qi * w * math.log2(w / py[y])
    return total


def _divergences(q, rows):
    """D(W(.|x) || p_Y) in nats for every input x."""
    py = {}
    for qi, row in zip(q, rows):
        if qi == 0:
            continue
        for y, w in row.items():
            py[y] = py.get(y, 0.0) + qi * w
    out = []
    for row in rows:
        d = 0.0
        for y, w in row.items():
            d += w * math.log(w / py[y])
        out.append(d)
    return out, py


def capacity(rows_exact, tol=1e-10, max_iter=100000):
    """Shannon capacity (bits) of the channel with exact sparse rows.

    Blahut-Arimoto.  Returns (C_bits, q, iterations, kkt_gap_bits) where
    kkt_gap = max_x D(W_x||p_Y) - I, which is >= 0 and 0 at the optimum;
    it certifies the numerical error of C.
    """
    rows = _float_rows(rows_exact)
    n = len(rows)
    q = [1.0 / n] * n
    it = 0
    for it in range(1, max_iter + 1):
        D, _ = _divergences(q, rows)
        mx = max(D)
        nq = [q[i] * math.exp(D[i] - mx) for i in range(n)]
        s = sum(nq)
        nq = [x / s for x in nq]
        delta = max(abs(nq[i] - q[i]) for i in range(n))
        q = nq
        if delta < tol:
            break
        if it % 50 == 0:
            D, _ = _divergences(q, rows)
            info = sum(q[i] * D[i] for i in range(n))
            if (max(D) - info) / math.log(2) < 1e-9:
                break
    D, _ = _divergences(q, rows)
    info = sum(q[i] * D[i] for i in range(n))
    gap = (max(D) - info) / math.log(2)
    return info / math.log(2), q, it, gap


# ----------------------------------------------------------------------
# Renyi capacity and Gallager E0 (exponentiated gradient)
# ----------------------------------------------------------------------

def _mirror_ascent(objective_grad, n, step=1.0, iters=4000, tol=1e-13):
    """Maximise a concave function over the simplex.

    objective_grad(q) -> (value, gradient list).  Exponentiated gradient
    with backtracking on the value.
    """
    q = [1.0 / n] * n
    val, grad = objective_grad(q)
    eta = step
    for _ in range(iters):
        while True:
            mx = max(eta * g for g in grad)
            nq = [q[i] * math.exp(eta * grad[i] - mx) for i in range(n)]
            s = sum(nq)
            nq = [x / s for x in nq]
            nval, ngrad = objective_grad(nq)
            if nval >= val - 1e-15 or eta < 1e-10:
                break
            eta *= 0.5
        delta = max(abs(nq[i] - q[i]) for i in range(n))
        q, val, grad = nq, nval, ngrad
        eta = min(eta * 1.05, 50.0)
        if delta < tol:
            break
    return val, q


def renyi_capacity(rows_exact, alpha):
    """Renyi capacity of order alpha (bits), Arimoto's formula

        C_alpha = max_q alpha/(alpha-1) * log sum_y (sum_x q_x W(y|x)^alpha)^(1/alpha)

    alpha = inf gives log sum_y max_x W(y|x) exactly (as a float of an
    exact Fraction sum).  alpha -> 1 recovers Shannon capacity.
    """
    if alpha == 1.0:
        return capacity(rows_exact)[0]
    if alpha == math.inf:
        best = {}
        for row in rows_exact:
            for y, w in row.items():
                if y not in best or w > best[y]:
                    best[y] = w
        return math.log2(float(sum(best.values(), Fraction(0))))
    rows = _float_rows(rows_exact)
    n = len(rows)
    # Precompute W^alpha sparse.
    wa = [{y: w ** alpha for y, w in row.items()} for row in rows]
    coef = alpha / (alpha - 1.0)

    def obj_grad(q):
        s = {}
        for qi, row in zip(q, wa):
            if qi == 0:
                continue
            for y, w in row.items():
                s[y] = s.get(y, 0.0) + qi * w
        total = sum(v ** (1.0 / alpha) for v in s.values())
        val = coef * math.log(total)
        # d/dq_x coef*log total = coef/total * (1/alpha) sum_y s_y^(1/alpha-1) W(y|x)^alpha
        grad = []
        for row in wa:
            g = 0.0
            for y, w in row.items():
                g += s[y] ** (1.0 / alpha - 1.0) * w
            grad.append(coef / total * g / alpha)
        return val, grad

    val, _ = _mirror_ascent(obj_grad, n)
    return val / math.log(2)


def gallager_e0(rows_exact, rho):
    """max_q E0(rho, q) in bits, E0 = -log sum_y (sum_x q_x W(y|x)^(1/(1+rho)))^(1+rho).

    rho = 1 gives the cutoff rate R0.  Note E0(rho) = rho * C_{1/(1+rho)}
    with C_alpha the Renyi capacity above; the lab checks this identity
    numerically instead of assuming it.
    """
    rows = _float_rows(rows_exact)
    n = len(rows)
    beta = 1.0 / (1.0 + rho)
    wb = [{y: w ** beta for y, w in row.items()} for row in rows]

    def obj_grad(q):
        s = {}
        for qi, row in zip(q, wb):
            if qi == 0:
                continue
            for y, w in row.items():
                s[y] = s.get(y, 0.0) + qi * w
        total = sum(v ** (1.0 + rho) for v in s.values())
        val = -math.log(total)
        grad = []
        for row in wb:
            g = 0.0
            for y, w in row.items():
                g += s[y] ** rho * w
            grad.append(-(1.0 + rho) * g / total)
        return val, grad

    val, _ = _mirror_ascent(obj_grad, n)
    return val / math.log(2)


# ----------------------------------------------------------------------
# Finite codebooks: exact correct-decoding probability
# ----------------------------------------------------------------------

def correct_decoding_probability(codebook_rows):
    """Exact optimal correct-decoding probability for a codebook whose
    rows are exact laws, messages uniform, ML decoding:
    P_c = (1/M) sum_y max_m W(y|m).  Returns a Fraction."""
    best = {}
    for row in codebook_rows:
        for y, w in row.items():
            if y not in best or w > best[y]:
                best[y] = w
    return sum(best.values(), Fraction(0)) / len(codebook_rows)


def best_codebook(rows_exact, M):
    """Exact best codebook of M rows by exhaustive subset search.
    Returns (P_c Fraction, tuple of row indices).  Only feasible when
    C(len(rows), M) is moderate; caller is responsible."""
    best_pc = None
    best_idx = None
    for idx in combinations(range(len(rows_exact)), M):
        pc = correct_decoding_probability([rows_exact[i] for i in idx])
        if best_pc is None or pc > best_pc:
            best_pc, best_idx = pc, idx
    return best_pc, best_idx


def greedy_codebook(rows_exact, M, restarts=1, seed=0):
    """Greedy + local-swap search for a codebook of M rows maximising
    exact P_c.  Deterministic given seed.  Returns (P_c, indices)."""
    import random

    rng = random.Random(seed)
    n = len(rows_exact)
    best_overall = None
    for r in range(restarts):
        if r == 0:
            chosen = []
        else:
            chosen = rng.sample(range(n), min(M, n))
        while len(chosen) < M:
            cand_best, cand_pc = None, None
            for i in range(n):
                if i in chosen:
                    continue
                pc = correct_decoding_probability(
                    [rows_exact[j] for j in chosen + [i]])
                if cand_pc is None or pc > cand_pc:
                    cand_best, cand_pc = i, pc
            chosen.append(cand_best)
        improved = True
        while improved:
            improved = False
            cur = correct_decoding_probability([rows_exact[j] for j in chosen])
            for pos in range(M):
                for i in range(n):
                    if i in chosen:
                        continue
                    trial = chosen[:]
                    trial[pos] = i
                    pc = correct_decoding_probability(
                        [rows_exact[j] for j in trial])
                    if pc > cur:
                        chosen, cur, improved = trial, pc, True
        pc = correct_decoding_probability([rows_exact[j] for j in chosen])
        if best_overall is None or pc > best_overall[0]:
            best_overall = (pc, tuple(sorted(chosen)))
    return best_overall


# ----------------------------------------------------------------------
# Feedback strategies
# ----------------------------------------------------------------------

def strategy_law(H, N, p, start, target_queue):
    """Exact departure law under departure feedback.

    Strategy: from slot ``start`` on, at the beginning of each slot
    inject enough packets to bring the queue up to ``target_queue``
    (the transmitter knows the queue exactly from departure feedback),
    until the budget of N packets is exhausted.  ``target_queue`` may
    be math.inf (inject everything at ``start``: no feedback use).
    """
    # state: (queue, injected_so_far, mask)
    dist = {(0, 0, 0): Fraction(1)}
    for t in range(H):
        nd = {}
        for (q, used, mask), pr in dist.items():
            inj = 0
            if t >= start and used < N:
                want = target_queue - q if target_queue != math.inf else N
                inj = max(0, min(want, N - used))
            q2, used2 = q + inj, used + inj
            if q2 == 0:
                key = (0, used2, mask)
                nd[key] = nd.get(key, Fraction(0)) + pr
            else:
                key = (q2 - 1, used2, mask | (1 << t))
                nd[key] = nd.get(key, Fraction(0)) + pr * p
                key = (q2, used2, mask)
                nd[key] = nd.get(key, Fraction(0)) + pr * (1 - p)
        dist = nd
    out = {}
    for (_, _, mask), pr in dist.items():
        if pr:
            out[mask] = out.get(mask, Fraction(0)) + pr
    return out


# ----------------------------------------------------------------------
# Observation ablations
# ----------------------------------------------------------------------

def coarsen_law(law, H, block):
    """Receiver sees departures only per block of ``block`` slots
    (count per block, timing inside the block erased)."""
    out = {}
    for mask, pr in law.items():
        key = tuple(
            bin(mask & (((1 << block) - 1) << s)).count("1")
            for s in range(0, H, block)
        )
        out[key] = out.get(key, Fraction(0)) + pr
    return out


def count_law(law):
    """Receiver sees only the total number of departures."""
    out = {}
    for mask, pr in law.items():
        k = bin(mask).count("1")
        out[k] = out.get(k, Fraction(0)) + pr
    return out


def queue_observation_law(schedule, p):
    """Receiver sees the queue length after service in every slot
    (much stronger observation).  Returns dict {tuple: Fraction}."""
    dist = {(0, ()): Fraction(1)}
    for inj in schedule:
        nd = {}
        for (q, hist), pr in dist.items():
            q += inj
            if q == 0:
                key = (0, hist + (0,))
                nd[key] = nd.get(key, Fraction(0)) + pr
            else:
                key = (q - 1, hist + (q - 1,))
                nd[key] = nd.get(key, Fraction(0)) + pr * p
                key = (q, hist + (q,))
                nd[key] = nd.get(key, Fraction(0)) + pr * (1 - p)
        dist = nd
    out = {}
    for (_, hist), pr in dist.items():
        out[hist] = out.get(hist, Fraction(0)) + pr
    return out


# ----------------------------------------------------------------------
# Divergences and information density
# ----------------------------------------------------------------------

def bernoulli_product_law(H, r):
    """Iid Bernoulli(r) departure pattern law, exact for Fraction r."""
    out = {}
    for mask in range(1 << H):
        k = bin(mask).count("1")
        out[mask] = r ** k * (1 - r) ** (H - k)
    return out


def kl_divergence(P, Q):
    """D(P||Q) in bits for exact laws P, Q (float result)."""
    total = 0.0
    for y, pr in P.items():
        if pr == 0:
            continue
        total += float(pr) * math.log2(float(pr) / float(Q[y]))
    return total


def total_variation(P, Q):
    """Exact total variation distance as a Fraction."""
    keys = set(P) | set(Q)
    return sum(
        abs(P.get(y, Fraction(0)) - Q.get(y, Fraction(0))) for y in keys
    ) / 2


def bhattacharyya(P, Q):
    """Bhattacharyya coefficient sum_y sqrt(P(y) Q(y)) (float)."""
    return sum(
        math.sqrt(float(P[y]) * float(Q.get(y, Fraction(0))))
        for y in P
    )


def information_density_moments(q, rows_exact):
    """Mean (capacity, bits) and variance (bits^2, channel dispersion
    analogue) of the information density log2(W(Y|X)/p_Y(Y)) under
    input distribution q."""
    rows = _float_rows(rows_exact)
    py = {}
    for qi, row in zip(q, rows):
        if qi == 0:
            continue
        for y, w in row.items():
            py[y] = py.get(y, 0.0) + qi * w
    mean = 0.0
    second = 0.0
    for qi, row in zip(q, rows):
        if qi == 0:
            continue
        for y, w in row.items():
            dens = math.log2(w / py[y])
            mean += qi * w * dens
            second += qi * w * dens * dens
    return mean, second - mean * mean


# ----------------------------------------------------------------------
# Closed-form information radius (discrete analogue of the paper's
# "matching the departure law at a suitable service rate")
# ----------------------------------------------------------------------

def radius_b(p, alpha=1.0):
    """The radius parameter b_alpha for service probability p (float).

    With r = b/(1+b), the Bernoulli(r) product law is the departure law
    of a saturated queue with service probability r, and the per-slot
    Renyi divergence contribution is the same whether the queue is
    empty or not exactly when

        p^alpha * b^(1-alpha) + (1-p)^alpha = 1,

    i.e. b_alpha = [p^alpha / (1 - (1-p)^alpha)]^(1/(alpha-1)).
    Limits: alpha -> 1 gives b = p (1-p)^((1-p)/p); alpha = inf gives
    b = p; alpha = 2, p = 1/2 gives b = 1/3.
    """
    p = float(p)
    if alpha == math.inf:
        return p
    if alpha == 1.0:
        return p * (1 - p) ** ((1 - p) / p)
    return (p ** alpha / (1 - (1 - p) ** alpha)) ** (1.0 / (alpha - 1.0))


def capacity_formula(H, N, p, alpha=1.0):
    """Closed-form Renyi capacity (bits) of the discrete channel:

        C_alpha(H, N) = log2 sum_{k=0}^{min(N,H)} C(H,k) b_alpha^k.

    For alpha = 1 this is the Shannon capacity.  The lab verifies the
    formula against Blahut-Arimoto / mirror-ascent numerics and against
    the radius identity D_alpha(W_x || Q_N) = C_alpha for every
    schedule x, where Q_N is the truncated output law below.
    """
    b = radius_b(p, alpha)
    total = sum(math.comb(H, k) * b ** k for k in range(min(N, H) + 1))
    return math.log2(total)


def optimal_output_law(H, N, b):
    """Q_N(y) proportional to b^|y| for |y| <= N, else 0.

    ``b`` may be a Fraction, in which case the law is exact.  This is
    the capacity-achieving output distribution (verified against
    Blahut-Arimoto); for N >= H it is the Bernoulli(r)^H product law
    with r = b/(1+b).
    """
    weights = {}
    for y in range(1 << H):
        k = bin(y).count("1")
        if k <= N:
            weights[y] = b ** k
    total = sum(weights.values())
    return {y: w / total for y, w in weights.items()}


def renyi_divergence(P, Q, alpha):
    """D_alpha(P||Q) in bits for exact/float laws P, Q (float result).
    alpha = 1 is KL divergence; alpha = inf is log max P(y)/Q(y)."""
    if alpha == 1.0:
        return sum(
            float(pr) * math.log2(float(pr) / float(Q[y]))
            for y, pr in P.items() if pr
        )
    if alpha == math.inf:
        return max(
            math.log2(float(pr) / float(Q[y]))
            for y, pr in P.items() if pr
        )
    total = sum(
        float(pr) ** alpha * float(Q[y]) ** (1 - alpha)
        for y, pr in P.items() if pr
    )
    return math.log2(total) / (alpha - 1.0)


def adaptive_two_packet_law(H, p, first, tau, slot_early, slot_late):
    """Exact departure law of a two-packet feedback strategy.

    Inject the first packet at slot ``first``.  Inject the second at
    ``slot_early`` if a departure has been observed in slots <= tau
    (and that slot is still in the future when the observation is
    known), otherwise at ``slot_late`` (only used if slot_late > tau,
    so the decision is causal).  ``p`` is a Fraction.
    """
    dist = {(0, 0, 0): Fraction(1)}  # queue, used, departure mask
    for t in range(H):
        nd = {}
        for (q, used, mask), pr in dist.items():
            inj = 0
            if t == first:
                inj += 1
            if used + inj < 2:
                departed_early = t > 0 and any(
                    (mask >> d) & 1 for d in range(min(tau, t - 1) + 1)
                )
                if departed_early and t == slot_early:
                    inj += 1
                elif not departed_early and t == slot_late and t > tau:
                    inj += 1
            q2, used2 = q + inj, used + inj
            if q2 == 0:
                key = (0, used2, mask)
                nd[key] = nd.get(key, Fraction(0)) + pr
            else:
                key = (q2 - 1, used2, mask | (1 << t))
                nd[key] = nd.get(key, Fraction(0)) + pr * p
                key = (q2, used2, mask)
                nd[key] = nd.get(key, Fraction(0)) + pr * (1 - p)
        dist = nd
    out = {}
    for (_, _, mask), pr in dist.items():
        if pr:
            out[mask] = out.get(mask, Fraction(0)) + pr
    return out
