"""Fair assignment of flagged applications to the model or to a team of analysts."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

LAMBDA = 0.057          # cost of a wrongful rejection, compared with a missed fraud


def load(path):
    z = np.load(path)
    return {k: z[k].astype(float) if z[k].dtype == np.float16 else z[k] for k in z.files}


def options(data, team):
    """Expected mistakes and cost for each case and option: every analyst, model accepts, model rejects."""
    p = data["p"].astype(float)[:, None]
    reject0, reject1 = data["reject_if_genuine"][:, team], data["reject_if_fraud"][:, team]
    zero = np.zeros_like(p)
    wrongful = np.hstack([(1 - p) * reject0, zero, 1 - p])
    missed = np.hstack([p * (1 - reject1), p, zero])
    return wrongful, missed, LAMBDA * wrongful + missed


def gap_weights(data):
    """Turns wrongful rejections into percentage points of the age gap over all genuine applicants."""
    young, old = data["genuine_estimate"]
    return np.where(data["older"], 100 / old, -100 / young)


def _program(rows, cols, n, cost, gap, t, cap, limit):
    m = len(rows); idx = np.arange(m); a = cols < t
    c, b = cost[rows, cols], np.full(t, float(cap))
    one_each = sp.csr_matrix((np.ones(m), (rows, idx)), shape=(n, m))
    A = sp.csr_matrix((np.ones(a.sum()), (cols[a], idx[a])), shape=(t, m))
    if limit is not None:                       # a slack variable with a high price keeps the problem solvable
        g, s = sp.csr_matrix(gap[rows, cols]), sp.csr_matrix([[-1.0]])
        A = sp.vstack([sp.hstack([A, sp.csr_matrix((t, 1))]), sp.hstack([g, s]), sp.hstack([-g, s])]).tocsr()
        b, c = np.r_[b, limit, limit], np.r_[c, 1000.0]
        one_each = sp.hstack([one_each, sp.csr_matrix((n, 1))]).tocsr()
    r = linprog(c, A_ub=A, b_ub=b, A_eq=one_each, b_eq=np.ones(n), bounds=(0, None), method="highs-ipm")
    if r.status != 0:
        raise RuntimeError(r.message)
    return r


def solve(data, team, limit=None, share=0.7):
    """Lowest expected cost with a workload limit per analyst and, optionally, a limit on the age gap (points).
    Solves a sample first to see which options can be ignored, then all cases; ignored options are checked at the end."""
    wrongful, _, cost = options(data, team)
    n, k = cost.shape; t = k - 2; cap = int(share * n / t); weights = gap_weights(data); gap = wrongful * weights[:, None]
    size = min(1000, n); q = np.random.default_rng(42).choice(n, size, replace=False); f = size / n
    r = _program(np.repeat(np.arange(size), k), np.tile(np.arange(k), size), size, cost[q], gap[q], t, cap * f, None if limit is None else limit * f)
    keep = None
    while True:
        price = r.ineqlin.marginals; reduced = cost.copy(); reduced[:, :t] -= price[:t]
        if limit is not None:
            reduced -= gap * (price[t] - price[t + 1])
        if keep is None:
            keep = reduced < reduced.min(1, keepdims=True) + 0.006
            keep[np.arange(n), cost[:, t:].argmin(1) + t] = True
        else:
            better = (reduced < r.eqlin.marginals[:, None] - 1e-7) & ~keep
            if not better.any():
                break
            keep |= better
        rows, cols = np.nonzero(keep)
        r = _program(rows, cols, n, cost, gap, t, cap, limit)
    x = np.zeros((n, k)); x[rows, cols] = r.x[:len(rows)]
    choice = x.argmax(1); used = np.bincount(choice, minlength=k)
    for i in np.flatnonzero(x.max(1) < 0.999):  # the few split cases: keep the workload limits after rounding
        if choice[i] < t and used[choice[i]] > cap:
            free = [o for o in range(k) if o >= t or used[o] < cap]
            new = min(free, key=lambda o: cost[i, o]); used[choice[i]] -= 1; used[new] += 1; choice[i] = new
    return choice, float((wrongful[np.arange(n), choice] * weights).sum()), cap


def decide(data, team, choice):
    """Looks up what the chosen decision-maker actually did (1 = reject)."""
    n = len(choice)
    table = np.hstack([data["decisions"][:, team], np.zeros((n, 1), int), np.ones((n, 1), int)])
    return table[np.arange(n), choice]


def model_only(data):
    return (data["p"] >= LAMBDA / (1 + LAMBDA)).astype(int)


def evaluate(data, reject):
    y, old = data["y"], data["older"]
    wrongful, missed = (reject == 1) & (y == 0), (reject == 0) & (y == 1)
    young_rate, old_rate = [100 * wrongful[old == g].sum() / data["genuine_true"][int(g)] for g in (False, True)]
    return dict(cost=100 * (LAMBDA * wrongful + missed).mean(), fraud_caught=100 * (1 - missed.sum() / (y == 1).sum()),
                under_50=young_rate, over_50=old_rate, gap=old_rate - young_rate)
