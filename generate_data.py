"""Creates a realistic sample dataset: data/students.csv (replace it with your real file later)."""
import numpy as np, pandas as pd

def main(n=500, path="data/students.csv"):
    rng = np.random.default_rng(42)
    kind = rng.choice(4, n, p=[.22, .35, .25, .18])
    # grade, attendance, behaviour, assignment_rate, study_hours, avg past failures
    prof = {0: (85, 94, 8.5, 92, 12, .05), 1: (68, 85, 7, 78, 8, .2),
            2: (55, 72, 5.5, 58, 5, .8), 3: (40, 55, 4, 35, 3, 1.6)}
    rows = []
    for t in kind:
        g, a, b, s, h, f = prof[t]
        beh = np.clip(rng.normal(b, 1), 1, 10)
        rows.append([np.clip(rng.normal(g, 7), 0, 100), np.clip(rng.normal(a, 6), 20, 100), beh,
                     np.clip(rng.normal(s, 10), 0, 100), np.clip(rng.normal(h, 2), 0, 25),
                     np.clip(beh + rng.normal(0, 1.2), 1, 10), min(rng.poisson(f), 4)])
    df = pd.DataFrame(rows, columns=["grade", "attendance", "behaviour", "assignment_rate",
                                     "study_hours", "participation", "previous_failures"]).round(1)
    df.insert(0, "student_id", [f"S{i:03d}" for i in range(1, n + 1)])
    score = (.5 * df.grade + .2 * df.attendance + 2 * df.behaviour + .1 * df.assignment_rate
             - 6 * df.previous_failures + rng.normal(0, 5, n))
    df["final_result"] = np.where(score >= 55, "Pass", "Fail")
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} students -> {path}")

if __name__ == "__main__":
    main()