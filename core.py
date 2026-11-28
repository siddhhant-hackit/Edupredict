import re
import numpy as np
import pandas as pd

TARGETS = [
    "final_result", "result", "pass_fail", "passfail", "status", "outcome",
    "pass", "passed", "final_grade", "final_marks", "g3",
]
NEG = ("fail", "absen", "backlog", "late", "miss")
IMMUTABLE_HINTS = ("previous", "past", "prior", "history")
ID_RE = r"(^|_)(id|roll|rollno|sr|sno|serial|name|index)(_|$)"
PASS = {"pass", "passed", "p", "yes", "y", "true", "1", "success", "qualified"}
label = lambda f: f.replace("_", " ")


def load(path_or_file, name=""):
    if str(name or path_or_file).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path_or_file)
    try:
        return pd.read_csv(path_or_file)
    except UnicodeDecodeError:
        if hasattr(path_or_file, "seek"):
            path_or_file.seek(0)
        return pd.read_csv(path_or_file, encoding="latin-1")


def clean_cols(df):
    df = df.copy()
    df.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
    return df


def find_target(df):
    return next((t for t in TARGETS if t in df.columns), None)


DERIVED_COLS = {"risk_pct", "risk_level", "batch", "pc1", "pc2", "model_spread", "needs_review"}


def detect_features(df, target):
    """Every numeric column except ID-like columns, derived output columns, and the target."""
    out = []
    for c in df.columns:
        if c == target or c in DERIVED_COLS:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.8 or s.nunique() < 2:
            continue
        sd = s.dropna()
        if re.search(ID_RE, c) or (
            sd.dtype.kind in "iu" and sd.is_unique and sd.max() - sd.min() + 1 == len(sd)
        ):
            continue
        out.append(c)
    return out


def find_id(df, feats, target):
    rest = [c for c in df.columns if c not in feats and c != target]
    return next((c for c in rest if re.search(ID_RE, c)), next((c for c in rest if df[c].dtype == object), None))


def make_stats(df, feats):
    out = {}
    for f in feats:
        col = pd.to_numeric(df[f], errors="coerce").dropna()
        std = float(col.std()) if len(col) > 1 else 1.0
        out[f] = {
            "median": float(col.median()),
            "q25": float(col.quantile(0.25)),
            "q75": float(col.quantile(0.75)),
            "min": float(col.min()),
            "max": float(col.max()),
            "std": std if std > 1e-9 else 1.0,
            "neg": any(n in f for n in NEG),
            "is_int": bool((col % 1 == 0).all()) if len(col) else False,
        }
    return out


def prepare(df, feats, stats=None):
    df = df.copy()
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    for f in feats:
        df[f] = pd.to_numeric(df[f], errors="coerce")
        df[f] = df[f].fillna(stats[f]["median"] if stats else df[f].median())
    return df


def target_to_fail(s):
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() > 0.9:
        if num.nunique() <= 2:
            return (num == num.min()).values, f"value {num.min():g} treated as Fail"
        cut = 0.4 * num.max()
        return (num < cut).values, f"values below {cut:g} treated as Fail"
    return (~s.astype(str).str.strip().str.lower().isin(PASS)).values, "anything except Pass treated as Fail"


def batch_display_name(raw_name, aliases=None):
    return (aliases or {}).get(raw_name, raw_name)


def risk_bucket(risk_pct, thresholds=None):
    t = thresholds or {"low_max": 30.0, "med_max": 60.0}
    low_max = float(t.get("low_max", 30.0))
    med_max = float(t.get("med_max", 60.0))
    if risk_pct <= low_max:
        return "Low"
    if risk_pct <= med_max:
        return "Medium"
    return "High"


def _ensemble_stats(X, model):
    """Return (spread_array, votes_per_row) across VotingClassifier sub-estimators when available."""
    if hasattr(model, "estimators_") and hasattr(model, "named_estimators_"):
        names = list(model.named_estimators_.keys())
        probs = np.vstack([est.predict_proba(X)[:, 1] * 100 for est in model.estimators_])
        spread = np.std(probs, axis=0).round(1)
        return spread, names, probs
    n = X.shape[0]
    return np.zeros(n, dtype=float), [], None


def single_uncertainty(row_dict, bundle):
    """Return individual estimator votes, spread, and borderline/review status for one student."""
    feats = bundle["features"]
    X1 = bundle["scaler"].transform(pd.DataFrame([{f: float(row_dict[f]) for f in feats}]))
    risk = float(bundle["model"].predict_proba(X1)[0, 1] * 100)
    spread, names, probs = _ensemble_stats(X1, bundle["model"])
    sp = float(spread[0])
    votes = (
        [{"model": n, "risk_pct": round(float(probs[i, 0]), 1)} for i, n in enumerate(names)]
        if probs is not None
        else [{"model": bundle.get("best", "Model"), "risk_pct": round(risk, 1)}]
    )
    needs_review = bool(sp >= 15.0 or (40.0 <= risk <= 60.0))
    return {"model_spread": sp, "needs_review": needs_review, "votes": votes}


def apply_model(df, b, thresholds=None, aliases=None):
    df = df.copy()
    X = b["scaler"].transform(df[b["features"]])
    raw_batches = [b["names"][int(c)] for c in b["kmeans"].predict(X)]
    df["batch"] = [batch_display_name(name, aliases) for name in raw_batches]
    df["risk_pct"] = (b["model"].predict_proba(X)[:, 1] * 100).round(1)
    t = thresholds or {"low_max": 30.0, "med_max": 60.0}
    low_max = float(t.get("low_max", 30.0))
    med_max = float(t.get("med_max", 60.0))
    df["risk_level"] = pd.cut(
        df.risk_pct, [-1, low_max, med_max, 101], labels=["Low", "Medium", "High"]
    ).astype(str)
    spread, _, _ = _ensemble_stats(X, b["model"])
    df["model_spread"] = spread
    df["needs_review"] = (df["model_spread"] >= 15.0) | ((df["risk_pct"] >= 40.0) & (df["risk_pct"] <= 60.0))
    pc = b["pca"].transform(X)
    df["pc1"], df["pc2"] = pc[:, 0].round(3), pc[:, 1].round(3)
    return df


def tips(row, stats):
    out = []
    for f, s in stats.items():
        v = row[f]
        if not s["neg"] and v < s["q25"]:
            out.append(
                f"{label(f).capitalize()} ({v:g}) is in the lowest 25% of the class (median {s['median']:g}): focus on improving it."
            )
        if s["neg"] and v > s["q75"]:
            out.append(
                f"{label(f).capitalize()} ({v:g}) is higher than most of the class (median {s['median']:g}): reduce it."
            )
    return out[:4] or ["Keep up the current routine."]


def _single_explainer(model, model_name, bg):
    import shap

    if "Logistic" in model_name or model.__class__.__name__ == "LogisticRegression":
        return shap.LinearExplainer(model, bg)
    return shap.TreeExplainer(model)


def build_explainer(bundle):
    try:
        model = bundle["model"]
        bg = bundle["bg"]
        if hasattr(model, "estimators_") and hasattr(model, "named_estimators_"):
            weights = bundle.get("weights") or [1.0] * len(model.estimators_)
            return [
                (float(w), _single_explainer(est, name, bg))
                for w, (name, est) in zip(weights, model.named_estimators_.items())
            ]
        return _single_explainer(model, bundle.get("best", ""), bg)
    except Exception as e:
        print("SHAP explanations disabled:", e)
        return None


def _raw_shap_vector(explainer, X_row):
    sv = explainer.shap_values(X_row)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv[0]


def explain(explainer, X_row, raw_row, feats):
    """SHAP: how much each feature pushes FAIL risk up (+) or down (-), as % of total influence."""
    if explainer is None:
        return []
    if isinstance(explainer, list):
        combined = np.zeros(len(feats), dtype=float)
        total_w = 0.0
        for w, sub in explainer:
            v = _raw_shap_vector(sub, X_row)
            norm = np.abs(v).sum() or 1.0
            combined += w * (v / norm)
            total_w += w
        v = combined / (total_w or 1.0)
    else:
        v = _raw_shap_vector(explainer, X_row)
    tot = np.abs(v).sum() or 1.0
    out = [
        {"feature": f, "impact": round(float(x / tot * 100), 1), "value": round(float(raw_row[f]), 1)}
        for f, x in zip(feats, v)
    ]
    return sorted(out, key=lambda d: -abs(d["impact"]))


def _score_single(row_dict, bundle, thresholds=None, aliases=None):
    feats = bundle["features"]
    df1 = pd.DataFrame([{f: float(row_dict[f]) for f in feats}])
    X1 = bundle["scaler"].transform(df1[feats])
    risk = float(bundle["model"].predict_proba(X1)[0, 1] * 100)
    raw_batch = bundle["names"][int(bundle["kmeans"].predict(X1)[0])]
    return round(risk, 1), batch_display_name(raw_batch, aliases), risk_bucket(risk, thresholds)


def counterfactual_path(
    row_dict, bundle, target_risk=30.0, immutable=None, weights=None, thresholds=None, aliases=None
):
    """Find a realistic, minimal-effort set of feature improvements to push fail risk <= target_risk."""
    feats = bundle["features"]
    stats = bundle["stats"]
    weights = weights or {}
    if immutable is None:
        immutable = {f for f in feats if any(h in f for h in IMMUTABLE_HINTS)}
    else:
        immutable = set(immutable)

    actionable = [f for f in feats if f not in immutable]
    cur = {f: float(row_dict[f]) for f in feats}
    start_risk, start_batch, start_level = _score_single(cur, bundle, thresholds, aliases)

    if start_risk <= target_risk or not actionable:
        return {
            "achieved": bool(start_risk <= target_risk),
            "already_safe": bool(start_risk <= target_risk),
            "start_risk": start_risk,
            "end_risk": start_risk,
            "start_batch": start_batch,
            "end_batch": start_batch,
            "end_level": start_level,
            "target_risk": float(target_risk),
            "steps": [],
            "simulated": cur,
        }

    orig = dict(cur)
    cur_risk = start_risk
    for _ in range(18):
        if cur_risk <= target_risk:
            break
        candidates_meta = []
        candidates_rows = []
        for f in actionable:
            st = stats[f]
            lo, hi = st.get("min", st["q25"]), st.get("max", st["q75"])
            span = max(hi - lo, 1e-6)
            if st["neg"]:
                target_bound = lo
                if cur[f] <= target_bound + 1e-6:
                    continue
                deltas = [-(cur[f] - target_bound) * frac for frac in (0.25, 0.5, 0.75, 1.0)]
            else:
                target_bound = hi
                if cur[f] >= target_bound - 1e-6:
                    continue
                deltas = [(target_bound - cur[f]) * frac for frac in (0.25, 0.5, 0.75, 1.0)]

            w_cost = float(weights.get(f, 1.0))
            for d in deltas:
                cand_val = float(np.clip(cur[f] + d, lo, hi))
                cand_val = float(round(cand_val)) if st.get("is_int") else float(round(cand_val, 1))
                if abs(cand_val - cur[f]) < 1e-6:
                    continue
                trial = dict(cur)
                trial[f] = cand_val
                effort = (abs(cand_val - cur[f]) / (st.get("std") or span)) * w_cost
                candidates_meta.append((f, cand_val, effort))
                candidates_rows.append([trial[k] for k in feats])

        if not candidates_rows:
            break
        X_cand = bundle["scaler"].transform(pd.DataFrame(candidates_rows, columns=feats))
        probs = bundle["model"].predict_proba(X_cand)[:, 1] * 100
        best_move = None
        for (f, cand_val, effort), new_risk_raw in zip(candidates_meta, probs):
            new_risk = round(float(new_risk_raw), 1)
            drop = cur_risk - new_risk
            if drop <= 0.05:
                continue
            efficiency = drop / max(effort, 0.05)
            if best_move is None or efficiency > best_move[0]:
                best_move = (efficiency, f, cand_val, new_risk)

        if best_move is None:
            break
        _, best_f, best_val, cur_risk = best_move
        cur[best_f] = best_val

    end_risk, end_batch, end_level = _score_single(cur, bundle, thresholds, aliases)
    steps = []
    for f in feats:
        if abs(cur[f] - orig[f]) >= 0.05:
            diff = round(cur[f] - orig[f], 1)
            sign = "+" if diff > 0 else ""
            steps.append(
                {
                    "feature": f,
                    "label": label(f).capitalize(),
                    "from": round(orig[f], 1),
                    "to": round(cur[f], 1),
                    "delta": f"{sign}{diff:g}",
                }
            )
    steps.sort(key=lambda s: abs(s["to"] - s["from"]) / (stats[s["feature"]].get("std") or 1.0), reverse=True)
    return {
        "achieved": bool(end_risk <= target_risk),
        "already_safe": False,
        "start_risk": start_risk,
        "end_risk": end_risk,
        "start_batch": start_batch,
        "end_batch": end_batch,
        "end_level": end_level,
        "target_risk": float(target_risk),
        "steps": steps,
        "simulated": {f: round(cur[f], 1) for f in feats},
    }


HABIT_HINTS = ("attend", "study", "assign", "participat", "behav", "hour", "absen", "late", "miss")
ACADEMIC_HINTS = ("grade", "score", "mark", "exam", "test", "quiz", "gpa", "cgpa")


def counterfactual_strategies(row_dict, bundle, target_risk=30.0, locked=None, thresholds=None, aliases=None):
    """Generate 3 distinct recovery strategies: Balanced, Habit-First, and Academic-First."""
    feats = bundle["features"]
    base_imm = {f for f in feats if any(h in f for h in IMMUTABLE_HINTS)}
    if locked:
        base_imm |= set(locked)

    actionable = [f for f in feats if f not in base_imm]
    habit_feats = [f for f in actionable if any(h in f for h in HABIT_HINTS)]
    acad_feats = [f for f in actionable if any(h in f for h in ACADEMIC_HINTS)]

    # Strategy 1: Balanced (slight difficulty penalty on raw grades so habits share the load)
    bal_weights = {f: (1.4 if f in acad_feats else 1.0) for f in actionable}
    balanced = counterfactual_path(
        row_dict, bundle, target_risk=target_risk, immutable=base_imm, weights=bal_weights, thresholds=thresholds, aliases=aliases
    )
    balanced["key"] = "balanced"
    balanced["title"] = "Balanced Minimum-Effort Path"
    balanced["subtitle"] = "Smallest overall change across all unlocked metrics."

    if balanced.get("already_safe"):
        return [balanced]

    strategies = [balanced]

    # Strategy 2: Habit-First (lock academic/grade columns if habit levers exist)
    if habit_feats and len(habit_feats) < len(actionable):
        habit_imm = base_imm | {f for f in actionable if f not in habit_feats}
        habits = counterfactual_path(
            row_dict, bundle, target_risk=target_risk, immutable=habit_imm, thresholds=thresholds, aliases=aliases
        )
        habits["key"] = "habits"
        habits["title"] = "Habit-First Path"
        habits["subtitle"] = "Focuses purely on attendance, study hours & daily habits."
        if habits["steps"]:
            strategies.append(habits)

    # Strategy 3: Academic-First (favor grade/assignment/exam features heavily)
    if acad_feats and len(acad_feats) < len(actionable):
        acad_weights = {f: (0.6 if f in acad_feats else 2.2) for f in actionable}
        academic = counterfactual_path(
            row_dict, bundle, target_risk=target_risk, immutable=base_imm, weights=acad_weights, thresholds=thresholds, aliases=aliases
        )
        academic["key"] = "academic"
        academic["title"] = "Academic-First Path"
        academic["subtitle"] = "Prioritizes raising grades and core academic scores."
        if academic["steps"] and academic["steps"] != balanced["steps"]:
            strategies.append(academic)

    return strategies


def nearest_safe_peer(row_dict, df, bundle, own_id=None):
    """Find closest Low-risk student in standardized feature space for peer benchmarking."""
    if df.empty:
        return None
    feats = bundle["features"]
    stats = bundle["stats"]
    safe = df[df["risk_level"] == "Low"]
    if safe.empty:
        safe = df.nsmallest(max(1, len(df) // 4), "risk_pct")
    if own_id is not None and "_id" in safe.columns:
        safe = safe[safe["_id"].astype(str) != str(own_id)]
    if safe.empty:
        return None

    X_safe = bundle["scaler"].transform(safe[feats])
    X_me = bundle["scaler"].transform(pd.DataFrame([{f: float(row_dict[f]) for f in feats}]))
    dists = np.linalg.norm(X_safe - X_me, axis=1)
    idx = int(np.argmin(dists))
    peer = safe.iloc[idx]

    gaps = []
    for f in feats:
        mine = float(row_dict[f])
        theirs = float(peer[f])
        is_neg = stats[f]["neg"]
        better = (theirs < mine - 0.1) if is_neg else (theirs > mine + 0.1)
        if better:
            diff = round(theirs - mine, 1)
            gaps.append(
                {
                    "feature": f,
                    "label": label(f).capitalize(),
                    "yours": round(mine, 1),
                    "peer": round(theirs, 1),
                    "gap": f"{'+' if diff > 0 else ''}{diff:g}",
                }
            )
    return {
        "peer_id": str(peer["_id"]) if "_id" in peer else "Peer",
        "batch": str(peer["batch"]),
        "risk_pct": float(peer["risk_pct"]),
        "similarity_distance": round(float(dists[idx]), 2),
        "gaps": gaps[:5],
    }


def evaluate_alerts(df, rules):
    """Evaluate configurable early-warning alert rules against active cohort."""
    if df.empty:
        return []
    ops = {
        ">": lambda s, v: s > v,
        ">=": lambda s, v: s >= v,
        "<": lambda s, v: s < v,
        "<=": lambda s, v: s <= v,
    }
    results = []
    for r in rules:
        if not r.get("enabled", 1):
            continue
        feat = r["feature"]
        if feat not in df.columns or r["op"] not in ops:
            continue
        col = pd.to_numeric(df[feat], errors="coerce")
        mask = ops[r["op"]](col, float(r["threshold"])).fillna(False)
        matched = df.loc[mask]
        ids = matched["_id"].astype(str).tolist() if "_id" in matched.columns else []
        results.append(
            {
                "id": r["id"],
                "name": r["name"],
                "feature": feat,
                "rule_text": f"{label(feat)} {r['op']} {r['threshold']:g}",
                "severity": r["severity"],
                "count": int(mask.sum()),
                "student_ids": ids[:25],
            }
        )
    return results


def class_insights(df, bundle):
    """Compute feature correlations with fail risk and risk concentration across batches."""
    if df.empty or len(df) < 3:
        return {"correlations": [], "high_risk_share": []}
    corrs = []
    risk = pd.to_numeric(df["risk_pct"], errors="coerce")
    for f in bundle["features"]:
        col = pd.to_numeric(df[f], errors="coerce")
        if col.std() > 1e-9 and risk.std() > 1e-9:
            c = float(col.corr(risk))
            if not np.isnan(c):
                corrs.append({"feature": label(f).capitalize(), "corr": round(c, 2)})
    corrs.sort(key=lambda d: -abs(d["corr"]))

    high = df[df["risk_level"] == "High"]
    total_high = max(len(high), 1)
    share = []
    for bname, grp in df.groupby("batch"):
        h_cnt = int((grp["risk_level"] == "High").sum())
        share.append(
            {
                "batch": bname,
                "total": int(len(grp)),
                "high_risk_count": h_cnt,
                "high_risk_pct": round(h_cnt / max(len(grp), 1) * 100, 1),
                "share_of_all_high": round(h_cnt / total_high * 100, 1),
            }
        )
    return {"correlations": corrs, "high_risk_share": share}


def simulate_cohort_policy(
    df,
    bundle,
    feature,
    delta,
    filter_batch=None,
    filter_feature=None,
    filter_op=None,
    filter_val=None,
    thresholds=None,
    aliases=None,
):
    """Simulate a class-wide or targeted policy adjustment and compare before vs. after risk."""
    if df.empty or feature not in bundle["features"]:
        raise ValueError("Invalid cohort or feature for policy simulation.")

    st = bundle["stats"][feature]
    lo, hi = st.get("min", st["q25"]), st.get("max", st["q75"])
    before_df = df.copy()
    mask = pd.Series(True, index=before_df.index)
    if filter_batch:
        mask &= before_df["batch"].astype(str) == str(filter_batch)
    if filter_feature and filter_feature in before_df.columns and filter_op in (">", ">=", "<", "<="):
        col = pd.to_numeric(before_df[filter_feature], errors="coerce")
        fv = float(filter_val)
        ops = {
            ">": col > fv,
            ">=": col >= fv,
            "<": col < fv,
            "<=": col <= fv,
        }
        mask &= ops[filter_op].fillna(False)

    after_in = before_df.copy()
    new_vals = np.clip(pd.to_numeric(after_in.loc[mask, feature], errors="coerce") + float(delta), lo, hi)
    if st.get("is_int"):
        new_vals = np.round(new_vals)
    else:
        new_vals = np.round(new_vals, 1)
    after_in.loc[mask, feature] = new_vals
    after_df = apply_model(after_in, bundle, thresholds=thresholds, aliases=aliases)

    def _snap_summary(d):
        return {
            "high_count": int((d["risk_level"] == "High").sum()),
            "med_count": int((d["risk_level"] == "Medium").sum()),
            "low_count": int((d["risk_level"] == "Low").sum()),
            "avg_risk": round(float(d["risk_pct"].mean()), 1),
            "batches": {k: int(v) for k, v in d["batch"].value_counts().to_dict().items()},
        }

    order = [batch_display_name(n, aliases) for n in bundle["order"]]
    rank = {n: i for i, n in enumerate(order)}
    rescued = int(((before_df["risk_level"] == "High") & (after_df["risk_level"] != "High")).sum())
    upgraded = int(
        sum(rank.get(a, 99) < rank.get(b, 99) for b, a in zip(before_df["batch"], after_df["batch"]))
    )

    deltas = (after_df["risk_pct"] - before_df["risk_pct"]).round(1)
    movers = []
    for idx in deltas.nsmallest(8).index:
        if deltas.loc[idx] < -0.1:
            movers.append(
                {
                    "student_id": str(before_df.loc[idx, "_id"]) if "_id" in before_df.columns else str(idx),
                    "before_risk": float(before_df.loc[idx, "risk_pct"]),
                    "after_risk": float(after_df.loc[idx, "risk_pct"]),
                    "delta": float(deltas.loc[idx]),
                    "before_batch": str(before_df.loc[idx, "batch"]),
                    "after_batch": str(after_df.loc[idx, "batch"]),
                }
            )

    return {
        "feature": feature,
        "label": label(feature).capitalize(),
        "delta": float(delta),
        "affected_count": int(mask.sum()),
        "total_students": int(len(before_df)),
        "before": _snap_summary(before_df),
        "after": _snap_summary(after_df),
        "rescued_from_high": rescued,
        "upgraded_batches": upgraded,
        "top_movers": movers,
    }


def intervention_roi(interventions, df):
    """Join logged interventions with current student risk to measure real impact & follow-up needs."""
    if df.empty or "_id" not in df.columns:
        return {
            "tracked_count": 0,
            "overall_avg_delta": 0.0,
            "improved_rate": 0.0,
            "by_category": [],
            "needs_followup": [],
            "enriched_map": {},
        }

    cur_map = {
        str(r["_id"]): {"risk_pct": float(r["risk_pct"]), "batch": str(r["batch"]), "risk_level": str(r["risk_level"])}
        for _, r in df.iterrows()
    }
    enriched_map = {}
    cat_buckets = {}
    all_deltas = []
    needs_followup = []

    for iv in interventions:
        sid = str(iv["student_id"])
        cur = cur_map.get(sid)
        start = iv.get("risk_at_start")
        if cur is None:
            continue
        cur_risk = cur["risk_pct"]
        delta = round(cur_risk - float(start), 1) if start is not None else None
        enriched_map[iv["id"]] = {
            "current_risk": cur_risk,
            "current_batch": cur["batch"],
            "delta": delta,
        }
        if delta is not None:
            all_deltas.append(delta)
            cat = iv["category"]
            b = cat_buckets.setdefault(
                cat, {"category": cat, "count": 0, "completed": 0, "deltas": [], "improved": 0}
            )
            b["count"] += 1
            if iv["status"] == "Completed":
                b["completed"] += 1
            b["deltas"].append(delta)
            if delta < 0:
                b["improved"] += 1
            if iv["status"] != "Completed" and delta >= 0 and cur_risk >= 50.0:
                needs_followup.append(
                    {
                        "id": iv["id"],
                        "student_id": sid,
                        "category": cat,
                        "action_plan": iv["action_plan"],
                        "start_risk": float(start),
                        "current_risk": cur_risk,
                        "delta": delta,
                    }
                )

    by_category = []
    for cat, b in cat_buckets.items():
        cnt = b["count"]
        by_category.append(
            {
                "category": cat,
                "count": cnt,
                "completed": b["completed"],
                "avg_delta": round(sum(b["deltas"]) / cnt, 1),
                "success_rate": round(b["improved"] / cnt * 100, 1),
            }
        )
    by_category.sort(key=lambda x: x["avg_delta"])
    needs_followup.sort(key=lambda x: -x["current_risk"])

    return {
        "tracked_count": len(all_deltas),
        "overall_avg_delta": round(sum(all_deltas) / len(all_deltas), 1) if all_deltas else 0.0,
        "improved_rate": round(sum(1 for d in all_deltas if d < 0) / len(all_deltas) * 100, 1) if all_deltas else 0.0,
        "by_category": by_category,
        "needs_followup": needs_followup[:10],
        "enriched_map": enriched_map,
    }
