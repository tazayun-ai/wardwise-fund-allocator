"""Step 3: NSGA-III picks which problems to fix.
Run:  python optimizer.py
Needs: problems_scored.csv (from step 2)  |  pip install pymoo
"""
import numpy as np
import pandas as pd
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.sampling import Sampling
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.operators.crossover.pntx import TwoPointCrossover
from pymoo.operators.mutation.bitflip import BitflipMutation
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize


class WardFundProblem(ElementwiseProblem):
    """One solution = a list of 0/1. 1 means 'fix this problem'."""

    def __init__(self, df, budget):
        self.df, self.budget = df, budget
        self.cost = df["repair_cost"].to_numpy()
        self.people = df["people_affected"].to_numpy()
        self.danger = df["danger_level"].to_numpy()
        self.urg = df["urgency"].to_numpy()
        # turn ward ids into 0..n-1 so we can sum per ward quickly
        self.ward_idx = pd.factorize(df["ward_id"])[0]
        self.n_wards = self.ward_idx.max() + 1
        self.ward_total_urg = np.bincount(self.ward_idx, weights=self.urg)
        super().__init__(n_var=len(df), n_obj=3, n_ieq_constr=1, xl=0, xu=1, vtype=bool)

    def _evaluate(self, x, out, *args, **kwargs):
        x = x.astype(float)
        # Goal 1: people helped (we MAXIMIZE, so put a minus sign)
        f1 = -(self.people * x).sum()
        # Goal 2: danger removed (maximize)
        f2 = -(self.danger * x).sum()
        # Goal 3: unfairness = gap between best-served and worst-served ward
        fixed_urg = np.bincount(self.ward_idx, weights=self.urg * x, minlength=self.n_wards)
        coverage = fixed_urg / self.ward_total_urg          # 0..1 per ward
        f3 = coverage.max() - coverage.min()
        out["F"] = [f1, f2, f3]
        # Rule: total cost must stay within budget (<= 0 means OK)
        out["G"] = [(self.cost * x).sum() - self.budget]


class CheapStart(Sampling):
    """Start with small random plans so they begin near the budget."""
    def _do(self, problem, n_samples, **kwargs):
        return np.random.random((n_samples, problem.n_var)) < 0.25


def optimize(df, budget, generations=300, seed=1):
    problem = WardFundProblem(df, budget)
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=12)
    algo = NSGA3(pop_size=len(ref_dirs), ref_dirs=ref_dirs, sampling=CheapStart(),
                 crossover=TwoPointCrossover(), mutation=BitflipMutation(prob=1.0, prob_var=1.0 / len(df)),
                 eliminate_duplicates=True)
    np.random.seed(seed)       # same inputs -> same plans every time (important for a live demo)
    res = minimize(problem, algo, ("n_gen", generations), seed=seed, verbose=False)
    return problem, res


def summarize(problem, x):
    x = x.astype(bool)
    d = problem.df[x]
    cov = (np.bincount(problem.ward_idx, weights=problem.urg * x, minlength=problem.n_wards)
           / problem.ward_total_urg)
    return {"cost": int(d.repair_cost.sum()), "problems_fixed": int(x.sum()),
            "wards_helped": int(d.ward_id.nunique()), "people_helped": int(d.people_affected.sum()),
            "danger_removed": int(d.danger_level.sum()), "unfairness": round(float(cov.max() - cov.min()), 2)}


def pick_three_plans(res):
    """From all good trade-offs, choose 3 easy-to-explain plans."""
    F = res.F
    people, danger, unfair = -F[:, 0], -F[:, 1], F[:, 2]
    # scale each goal to 0..1 where 1 = best
    s = lambda a, higher_better: (a - a.min()) / (a.max() - a.min() + 1e-9) if higher_better \
        else 1 - (a - a.min()) / (a.max() - a.min() + 1e-9)
    score = s(people, True) + s(danger, True) + s(unfair, False)
    return {"Most people": int(np.argmax(people)),
            "Fairest": int(np.argmin(unfair)),
            "Balanced": int(np.argmax(score))}


if __name__ == "__main__":
    df = pd.read_csv("problems_scored.csv")
    BUDGET = 5000   # thousand rupees = Rs 50 lakh
    print(f"Fixing everything costs {df.repair_cost.sum()}  |  budget is {BUDGET}")
    problem, res = optimize(df, BUDGET)
    print("Good trade-off plans found:", len(res.X))

    picks = pick_three_plans(res)
    rows = []
    for name, i in picks.items():
        rows.append({"plan": name, **summarize(problem, res.X[i])})
        out = df[res.X[i].astype(bool)][["problem_id", "ward_id", "type", "repair_cost", "urgency"]]
        out.to_csv(f"plan_{name.replace(' ', '_').lower()}.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv("plans_summary.csv", index=False)
    print(table.to_string(index=False))
