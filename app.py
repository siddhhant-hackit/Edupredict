import hmac
import io
import json
import os
import secrets
import time
from collections import defaultdict, deque
from functools import wraps

import joblib
import pandas as pd
from flask import Flask, abort, jsonify, redirect, render_template, request, send_file, session, url_for
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user

import db
import train
from core import (
    apply_model,
    batch_display_name,
    build_explainer,
    class_insights,
    clean_cols,
    counterfactual_path,
    counterfactual_strategies,
    evaluate_alerts,
    explain,
    intervention_roi,
    label,
    load,
    nearest_safe_peer,
    prepare,
    simulate_cohort_policy,
    single_uncertainty,
    tips,
)

# ---------- setup ----------
os.makedirs("data", exist_ok=True)
if not os.path.exists("data/secret.key"):
    with open("data/secret.key", "w", encoding="utf-8") as f:
        f.write(secrets.token_hex(32))
with open("data/secret.key", "r", encoding="utf-8") as f:
    SECRET = f.read().strip()

TEACHER_USER = os.environ.get("TEACHER_USER", "teacher")
TEACHER_PASS = os.environ.get("TEACHER_PASS", "teacher123")

app = Flask(__name__)
app.secret_key = SECRET
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB upload cap

lm = LoginManager(app)
lm.login_view = "login"

db.init_db()

state = {"bundle": None, "explainer": None}
LOGIN_FAILS = defaultdict(deque)
MAX_LOGIN_ATTEMPTS = 10
LOGIN_WINDOW_SEC = 300


def _load_or_upgrade_bundle():
    if not os.path.exists("model/bundle.pkl"):
        train.main()
    b = joblib.load("model/bundle.pkl")
    first_feat = b["features"][0]
    if "min" not in b["stats"][first_feat] or "brier" not in b.get("metrics", {}):
        b, _ = train.train_bundle("data/students.csv", save_outputs=True)
    state["bundle"] = b
    state["explainer"] = build_explainer(b)


_load_or_upgrade_bundle()


def _thresholds():
    return db.get_setting("risk_thresholds", db.DEFAULT_THRESHOLDS)


def _aliases():
    return db.get_setting("batch_aliases", {})


def _display_order():
    b = state["bundle"]
    aliases = _aliases()
    return [batch_display_name(n, aliases) for n in b["order"]]


def _bootstrap_initial_snapshot():
    snap, _ = db.get_active_snapshot()
    if snap is not None:
        return
    b = state["bundle"]
    src = "data/students_batched.csv" if os.path.exists("data/students_batched.csv") else "data/students.csv"
    df = clean_cols(pd.read_csv(src))
    df = apply_model(prepare(df, b["features"], b["stats"]), b, thresholds=_thresholds(), aliases=_aliases())
    db.save_snapshot("Baseline Cohort", df, idcol=b["idcol"], set_active=True, features=b["features"])


_bootstrap_initial_snapshot()


def _active_df():
    snap, df = db.get_active_snapshot()
    if snap is None or df.empty:
        return None, pd.DataFrame()
    b = state["bundle"]
    if "needs_review" not in df.columns and all(f in df.columns for f in b["features"]):
        df = apply_model(prepare(df, b["features"], b["stats"]), b, thresholds=_thresholds(), aliases=_aliases())
        db.save_snapshot(snap["name"], df, idcol="_id", set_active=True, features=b["features"])
    return snap, df


# ---------- CSRF, rate limiting & auth ----------
def get_csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(24)
    return session["_csrf"]


@app.context_processor
def inject_csrf():
    return {"csrf_token": get_csrf_token()}


def verify_csrf():
    expected = session.get("_csrf", "")
    provided = request.form.get("_csrf") or request.headers.get("X-CSRF-Token") or ""
    if not expected or not provided or not hmac.compare_digest(str(expected), str(provided)):
        abort(403, description="Invalid or missing CSRF token.")


def _client_ip():
    return (request.headers.get("X-Forwarded-For") or request.remote_addr or "local").split(",")[0].strip()


def _is_rate_limited(ip):
    now = time.monotonic()
    q = LOGIN_FAILS[ip]
    while q and now - q[0] > LOGIN_WINDOW_SEC:
        q.popleft()
    return len(q) >= MAX_LOGIN_ATTEMPTS


def _record_login_fail(ip):
    LOGIN_FAILS[ip].append(time.monotonic())


def _clear_login_fails(ip):
    LOGIN_FAILS.pop(ip, None)


eq = lambda a, b: hmac.compare_digest(a.encode(), b.encode())


class User(UserMixin):
    def __init__(self, uid, role):
        self.id, self.role = uid, role

    @property
    def sid(self):
        return self.id[2:]


@lm.user_loader
def load_user(uid):
    if uid == "teacher":
        return User(uid, "teacher")
    return User(uid, "student") if uid.startswith("s:") else None


def teacher_only(f):
    @wraps(f)
    def w(*a, **k):
        if not current_user.is_authenticated:
            return lm.unauthorized()
        if current_user.role != "teacher":
            return redirect(url_for("me"))
        return f(*a, **k)

    return w


@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("index" if current_user.role == "teacher" else "me"))
    err = None
    if request.method == "POST":
        verify_csrf()
        ip = _client_ip()
        if _is_rate_limited(ip):
            return render_template("login.html", error="Too many failed login attempts. Please wait 5 minutes."), 429
        role = request.form.get("role", "student")
        u = request.form.get("username", "").strip()
        p = request.form.get("password", "").strip()
        if role == "teacher" and eq(u, TEACHER_USER) and eq(p, TEACHER_PASS):
            _clear_login_fails(ip)
            login_user(User("teacher", "teacher"))
            return redirect(url_for("index"))
        _, df = _active_df()
        known_ids = set(df["_id"].astype(str)) if not df.empty and "_id" in df.columns else set()
        if role == "student" and u in known_ids and db.verify_student_password(u, p):
            _clear_login_fails(ip)
            login_user(User("s:" + u, "student"))
            return redirect(url_for("me"))
        _record_login_fail(ip)
        err = "Wrong ID or password."
    return render_template("login.html", error=err)


@app.route("/logout")
def logout():
    logout_user()
    return redirect(url_for("login"))


# ---------- helpers ----------
def summary(df):
    b = state["bundle"]
    order = _display_order()
    if df.empty:
        return []
    g = (
        df.groupby("batch")
        .agg(count=("batch", "size"), risk=("risk_pct", "mean"), **{f: (f, "mean") for f in b["show"]})
        .round(1)
    )
    return [
        {
            "name": n,
            "count": int(g.loc[n, "count"]),
            "risk": float(g.loc[n, "risk"]),
            "stats": {f: float(g.loc[n, f]) for f in b["show"]},
        }
        for n in order
        if n in g.index
    ]


def _enrich_with_trends(df, snap_id):
    prev_meta, prev_map = db.get_previous_snapshot_map(snap_id)
    order = _display_order()
    rank_idx = {n: i for i, n in enumerate(order)}
    records = json.loads(df.to_json(orient="records"))
    moved_better, moved_worse = 0, 0
    for rec in records:
        sid = str(rec.get("_id", ""))
        prev = prev_map.get(sid)
        if prev:
            delta = round(float(rec["risk_pct"]) - float(prev["risk_pct"]), 1)
            rec["prev_risk"] = float(prev["risk_pct"])
            rec["risk_delta"] = delta
            rec["prev_batch"] = prev["batch"]
            cur_r = rank_idx.get(rec["batch"], 99)
            prev_r = rank_idx.get(prev["batch"], 99)
            if cur_r < prev_r or delta <= -5:
                rec["trend"] = "Improved"
                moved_better += 1
            elif cur_r > prev_r or delta >= 5:
                rec["trend"] = "Declined"
                moved_worse += 1
            else:
                rec["trend"] = "Stable"
        else:
            rec["prev_risk"] = None
            rec["risk_delta"] = None
            rec["prev_batch"] = None
            rec["trend"] = "New" if prev_meta else None
    drift = (
        {
            "prev_name": prev_meta["name"],
            "improved": moved_better,
            "declined": moved_worse,
            "avg_delta": round(
                sum(r["risk_delta"] for r in records if r["risk_delta"] is not None)
                / max(sum(1 for r in records if r["risk_delta"] is not None), 1),
                1,
            ),
        }
        if prev_meta
        else None
    )
    return records, drift


def _feature_fields():
    b = state["bundle"]
    out = []
    for f in b["features"]:
        st = b["stats"][f]
        step = 1 if st.get("is_int") else 0.1
        out.append(
            {
                "key": f,
                "label": label(f).capitalize(),
                "median": round(st["median"], 1),
                "min": round(st["min"], 1),
                "max": round(st["max"], 1),
                "step": step,
                "neg": st["neg"],
            }
        )
    return out


# ---------- teacher routes ----------
@app.route("/")
@teacher_only
def index():
    b = state["bundle"]
    snap, df = _active_df()
    students, drift = _enrich_with_trends(df, snap["id"]) if snap else ([], None)
    rules = db.list_alert_rules()
    alerts = evaluate_alerts(df, rules)
    insights = class_insights(df, b)
    interventions = db.list_interventions()
    roi = intervention_roi(interventions, df)
    review_count = int(df["needs_review"].sum()) if not df.empty and "needs_review" in df.columns else 0
    snapshots = db.list_snapshots()
    req_feats = set(b["features"])
    for s in snapshots:
        s["compatible"] = s["features"] is None or req_feats.issubset(set(s["features"]))

    thresholds = _thresholds()
    aliases = _aliases()
    order = _display_order()
    initial_tab = request.args.get("tab", "overview")
    if initial_tab not in ("overview", "simulator", "alerts", "studio"):
        initial_tab = "overview"

    return render_template(
        "index.html",
        students=students,
        batches=summary(df),
        importance=b["importance"],
        metrics=b["metrics"],
        order=order,
        raw_order=b["order"],
        compare=b["compare"],
        best=b["best"],
        fields=_feature_fields(),
        features=b["features"],
        show=b["show"],
        idcol=b["idcol"],
        snapshots=snapshots,
        active_snap=snap,
        drift=drift,
        alerts=alerts,
        rules=rules,
        insights=insights,
        interventions=interventions,
        roi=roi,
        review_count=review_count,
        thresholds=thresholds,
        aliases=aliases,
        initial_tab=initial_tab,
        error=request.args.get("error"),
        msg=request.args.get("msg"),
    )


@app.route("/upload", methods=["POST"])
@teacher_only
def upload():
    verify_csrf()
    b = state["bundle"]
    f = request.files.get("file")
    snap_name = request.form.get("snapshot_name", "").strip()
    if not f or not f.filename:
        return redirect(url_for("index", tab="studio", error="Please choose a CSV or Excel file."))
    try:
        raw = clean_cols(load(f, f.filename))
        scored = apply_model(
            prepare(raw, b["features"], b["stats"]),
            b,
            thresholds=_thresholds(),
            aliases=_aliases(),
        )
        name = snap_name or os.path.splitext(f.filename)[0][:40]
        db.save_snapshot(name, scored, idcol=b["idcol"], set_active=True, features=b["features"])
        return redirect(url_for("index", tab="overview", msg=f"Saved cohort snapshot '{name}' ({len(scored)} students)."))
    except Exception as e:
        return redirect(url_for("index", tab="studio", error=f"Could not read file. {e}"))


@app.route("/retrain", methods=["POST"])
@teacher_only
def retrain():
    verify_csrf()
    f = request.files.get("file")
    k_choice = request.form.get("k_choice", "auto")
    snap_name = request.form.get("snapshot_name", "").strip()
    if not f or not f.filename:
        return redirect(url_for("index", tab="studio", error="Please choose a training CSV or Excel file."))
    try:
        raw = load(f, f.filename)
        b, scored = train.train_bundle(raw, k_choice=k_choice, save_outputs=True)
        state["bundle"] = b
        state["explainer"] = build_explainer(b)
        scored = apply_model(scored, b, thresholds=_thresholds(), aliases=_aliases())
        name = snap_name or f"Retrained ({os.path.splitext(f.filename)[0][:25]})"
        db.save_snapshot(name, scored, idcol=b["idcol"], set_active=True, features=b["features"])
        return redirect(
            url_for(
                "index",
                tab="studio",
                msg=f"Retrained model: {b['best']} ({b['metrics']['accuracy']}% accuracy, {b['metrics']['batches']} batches).",
            )
        )
    except Exception as e:
        return redirect(url_for("index", tab="studio", error=f"Retrain failed: {e}"))


@app.route("/snapshots/activate", methods=["POST"])
@teacher_only
def activate_snapshot():
    verify_csrf()
    b = state["bundle"]
    try:
        sid = int(request.form["snapshot_id"])
        sdf = db.get_snapshot_df(sid)
        missing = [f for f in b["features"] if f not in sdf.columns]
        if missing:
            raise ValueError(
                f"Snapshot lacks features required by the active model ({', '.join(missing)}). Retrain on it instead."
            )
        db.set_active_snapshot(sid)
        return redirect(url_for("index", tab="overview", msg="Switched active cohort snapshot."))
    except Exception as e:
        return redirect(url_for("index", tab="studio", error=str(e)))


@app.route("/snapshots/delete", methods=["POST"])
@teacher_only
def remove_snapshot():
    verify_csrf()
    try:
        db.delete_snapshot(int(request.form["snapshot_id"]))
        return redirect(url_for("index", tab="studio", msg="Deleted snapshot."))
    except Exception as e:
        return redirect(url_for("index", tab="studio", error=str(e)))


@app.route("/settings", methods=["POST"])
@teacher_only
def update_settings():
    verify_csrf()
    b = state["bundle"]
    try:
        low_max = float(request.form.get("low_max", 30))
        med_max = float(request.form.get("med_max", 60))
        if not (5 <= low_max < med_max <= 95):
            raise ValueError("Risk cutoffs must satisfy 5 <= Low < Medium <= 95.")
        thresholds = {"low_max": low_max, "med_max": med_max}
        db.set_setting("risk_thresholds", thresholds)

        aliases = {}
        for raw_name in b["order"]:
            custom = request.form.get(f"alias_{raw_name}", "").strip()
            if custom and custom != raw_name:
                aliases[raw_name] = custom[:32]
        db.set_setting("batch_aliases", aliases)

        # Re-score all compatible snapshots so longitudinal trends stay consistent
        updated_cnt = 0
        for s in db.list_snapshots():
            sdf = db.get_snapshot_df(s["id"])
            if not sdf.empty and all(f in sdf.columns for f in b["features"]):
                updated = apply_model(
                    prepare(sdf, b["features"], b["stats"]), b, thresholds=thresholds, aliases=aliases
                )
                db.save_snapshot(
                    s["name"], updated, idcol="_id", set_active=bool(s["is_active"]), features=b["features"]
                )
                updated_cnt += 1

        return redirect(
            url_for("index", tab="studio", msg=f"Updated risk thresholds and batch labels across {updated_cnt} snapshot(s).")
        )
    except Exception as e:
        return redirect(url_for("index", tab="studio", error=str(e)))


@app.route("/predict", methods=["POST"])
@teacher_only
def predict():
    verify_csrf()
    b = state["bundle"]
    payload = request.get_json(silent=True) or {}
    try:
        row_dict = {f: float(payload[f]) for f in b["features"]}
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Please provide valid numeric values for all student features."), 400

    try:
        target_risk = float(payload.get("target_risk", _thresholds()["low_max"]))
    except (TypeError, ValueError):
        target_risk = 30.0

    row = pd.DataFrame([row_dict])
    thresholds = _thresholds()
    aliases = _aliases()
    out = apply_model(row.copy(), b, thresholds=thresholds, aliases=aliases).iloc[0]
    expl = state["explainer"]
    why = explain(expl, b["scaler"].transform(row[b["features"]]), row.iloc[0], b["features"]) if expl else []
    locked = payload.get("locked") or []
    strategies = counterfactual_strategies(
        row_dict, b, target_risk=target_risk, locked=locked, thresholds=thresholds, aliases=aliases
    )
    recovery = strategies[0] if strategies else counterfactual_path(
        row_dict, b, target_risk=target_risk, immutable=locked, thresholds=thresholds, aliases=aliases
    )
    uncertainty = single_uncertainty(row_dict, b)
    return jsonify(
        batch=out.batch,
        risk=float(out.risk_pct),
        level=out.risk_level,
        tips=tips(out, b["stats"]),
        why=why,
        recovery=recovery,
        strategies=strategies,
        uncertainty=uncertainty,
    )


@app.route("/counterfactual", methods=["POST"])
@teacher_only
def counterfactual():
    verify_csrf()
    b = state["bundle"]
    payload = request.get_json(silent=True) or {}
    try:
        row_dict = {f: float(payload[f]) for f in b["features"]}
        target_risk = float(payload.get("target_risk", _thresholds()["low_max"]))
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Invalid feature payload."), 400
    immutable = payload.get("immutable")
    strategies = counterfactual_strategies(
        row_dict,
        b,
        target_risk=target_risk,
        locked=immutable,
        thresholds=_thresholds(),
        aliases=_aliases(),
    )
    rec = strategies[0] if strategies else counterfactual_path(
        row_dict,
        b,
        target_risk=target_risk,
        immutable=immutable,
        thresholds=_thresholds(),
        aliases=_aliases(),
    )
    rec["strategies"] = strategies
    return jsonify(rec)


@app.route("/policy-simulate", methods=["POST"])
@teacher_only
def policy_simulate():
    verify_csrf()
    b = state["bundle"]
    _, df = _active_df()
    payload = request.get_json(silent=True) or {}
    feature = (payload.get("feature") or "").strip()
    try:
        delta = float(payload.get("delta", 0))
    except (TypeError, ValueError):
        return jsonify(error="Adjustment delta must be a number."), 400
    filter_batch = (payload.get("filter_batch") or "").strip() or None
    filter_feature = (payload.get("filter_feature") or "").strip() or None
    filter_op = (payload.get("filter_op") or "").strip() or None
    filter_val = payload.get("filter_val")
    if filter_feature and filter_op:
        try:
            filter_val = float(filter_val)
        except (TypeError, ValueError):
            return jsonify(error="Filter threshold must be numeric."), 400
    try:
        res = simulate_cohort_policy(
            df,
            b,
            feature=feature,
            delta=delta,
            filter_batch=filter_batch,
            filter_feature=filter_feature,
            filter_op=filter_op,
            filter_val=filter_val,
            thresholds=_thresholds(),
            aliases=_aliases(),
        )
        return jsonify(res)
    except ValueError as e:
        return jsonify(error=str(e)), 400


# ---------- interventions & alert rules API ----------
@app.route("/interventions", methods=["POST"])
@teacher_only
def create_intervention():
    verify_csrf()
    payload = request.get_json(silent=True) or request.form
    sid = (payload.get("student_id") or "").strip()
    category = (payload.get("category") or "Academic Tutoring").strip()
    action_plan = (payload.get("action_plan") or "").strip()
    notes = (payload.get("notes") or "").strip()
    if not sid or not action_plan:
        if request.is_json:
            return jsonify(error="Student ID and action plan are required."), 400
        return redirect(url_for("index", tab="alerts", error="Student ID and action plan are required."))

    _, df = _active_df()
    risk_start = None
    if not df.empty and "_id" in df.columns:
        m = df[df["_id"].astype(str) == sid]
        if not m.empty:
            risk_start = float(m.iloc[0]["risk_pct"])
    item = db.add_intervention(sid, category, action_plan, notes=notes, risk_at_start=risk_start)
    if request.is_json:
        return jsonify(item=item), 201
    if request.form.get("source") == "dashboard":
        return redirect(url_for("index", tab="alerts", msg=f"Logged intervention for {sid}."))
    return redirect(url_for("student", sid=sid, msg="Intervention logged."))


@app.route("/interventions/<int:iid>/update", methods=["POST"])
@teacher_only
def update_intervention(iid):
    verify_csrf()
    payload = request.get_json(silent=True) or request.form
    status = payload.get("status")
    notes = payload.get("notes")
    try:
        item = db.update_intervention(iid, status=status, notes=notes)
        if request.is_json:
            return jsonify(item=item)
        return redirect(url_for("index", tab="alerts", msg="Intervention updated."))
    except ValueError as e:
        if request.is_json:
            return jsonify(error=str(e)), 404
        return redirect(url_for("index", tab="alerts", error=str(e)))


@app.route("/interventions/<int:iid>/delete", methods=["POST"])
@teacher_only
def remove_intervention(iid):
    verify_csrf()
    db.delete_intervention(iid)
    if request.is_json:
        return jsonify(ok=True)
    return redirect(url_for("index", tab="alerts", msg="Intervention deleted."))


@app.route("/alerts", methods=["POST"])
@teacher_only
def create_alert():
    verify_csrf()
    name = request.form.get("name", "").strip()
    feature = request.form.get("feature", "").strip()
    op = request.form.get("op", ">=").strip()
    severity = request.form.get("severity", "High").strip()
    try:
        threshold = float(request.form.get("threshold", 0))
        if not name or not feature:
            raise ValueError("Alert name and feature are required.")
        db.add_alert_rule(name, feature, op, threshold, severity=severity)
        return redirect(url_for("index", tab="alerts", msg=f"Added alert rule '{name}'."))
    except Exception as e:
        return redirect(url_for("index", tab="alerts", error=str(e)))


@app.route("/alerts/<int:rid>/toggle", methods=["POST"])
@teacher_only
def toggle_alert(rid):
    verify_csrf()
    db.toggle_alert_rule(rid)
    return redirect(url_for("index", tab="alerts"))


@app.route("/alerts/<int:rid>/delete", methods=["POST"])
@teacher_only
def remove_alert(rid):
    verify_csrf()
    db.delete_alert_rule(rid)
    return redirect(url_for("index", tab="alerts", msg="Alert rule deleted."))


# ---------- exports & password management ----------
@app.route("/download")
@teacher_only
def download():
    _, df = _active_df()
    if df.empty:
        abort(404)
    drop_cols = [c for c in ("pc1", "pc2", "_id") if c in df.columns]
    buf = io.BytesIO()
    df.drop(columns=drop_cols).to_excel(buf, index=False)
    buf.seek(0)
    return send_file(
        buf,
        as_attachment=True,
        download_name="student_batches.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/logins")
@teacher_only
def logins():
    _, df = _active_df()
    ids = df["_id"].astype(str).tolist() if not df.empty and "_id" in df.columns else []
    rows = db.get_student_logins(ids)
    buf = io.BytesIO(pd.DataFrame(rows).to_csv(index=False).encode())
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name="student_logins.csv", mimetype="text/csv")


@app.route("/student/<path:sid>/reset-password", methods=["POST"])
@teacher_only
def reset_student_pw(sid):
    verify_csrf()
    new_pw = db.reset_student_password(sid)
    return redirect(url_for("student", sid=sid, msg=f"Password reset for {sid}. New temporary password: {new_pw}"))


# ---------- student profile ----------
def student_page(sid, own):
    b = state["bundle"]
    _, df = _active_df()
    if df.empty:
        abort(404)
    m = df[df["_id"].astype(str) == str(sid)]
    if m.empty:
        abort(404)

    row, st = m.iloc[0], b["stats"]
    expl = state["explainer"]
    why = explain(expl, b["scaler"].transform(m[b["features"]].iloc[[0]]), row, b["features"]) if expl else []

    def standing(f):
        v = row[f]
        return round(float((df[f] >= v).mean() if st[f]["neg"] else (df[f] <= v).mean()) * 100)

    radar = [{"feature": f, "score": standing(f)} for f in [i["feature"] for i in b["importance"]][:8]]
    order_feats = [w["feature"] for w in why if w["impact"] > 0] or sorted(b["features"], key=standing)
    plan = []
    for f in order_feats:
        v, med = float(row[f]), st[f]["median"]
        if (v > med) if st[f]["neg"] else (v < med):
            verb = "Reduce" if st[f]["neg"] else "Raise"
            plan.append(
                {
                    "area": label(f).capitalize(),
                    "now": round(v, 1),
                    "target": round(med, 1),
                    "action": f"{verb} {label(f)} from {v:g} to about {med:g} (class median).",
                }
            )

    vals = [
        {"feature": label(f).capitalize(), "value": round(float(row[f]), 1), "median": round(st[f]["median"], 1)}
        for f in b["features"]
    ]
    row_dict = {f: float(row[f]) for f in b["features"]}
    thresholds = _thresholds()
    aliases = _aliases()
    strategies = counterfactual_strategies(
        row_dict, b, target_risk=thresholds["low_max"], thresholds=thresholds, aliases=aliases
    )
    recovery = strategies[0] if strategies else counterfactual_path(
        row_dict, b, target_risk=thresholds["low_max"], thresholds=thresholds, aliases=aliases
    )
    uncertainty = single_uncertainty(row_dict, b)
    peer = nearest_safe_peer(row_dict, df, b, own_id=sid)
    history = db.get_student_history(sid)
    interventions = db.list_interventions(sid)
    roi_map = intervention_roi(interventions, df)["enriched_map"]

    return render_template(
        "profile.html",
        sid=sid,
        own=own,
        batch=row.batch,
        risk=float(row.risk_pct),
        level=row.risk_level,
        avg=round(sum(standing(f) for f in b["features"]) / len(b["features"])),
        radar=radar,
        why=why,
        plan=plan[:4],
        vals=vals,
        order=_display_order(),
        recovery=recovery,
        strategies=strategies,
        uncertainty=uncertainty,
        peer=peer,
        history=history,
        interventions=interventions,
        roi_map=roi_map,
        msg=request.args.get("msg"),
        error=request.args.get("error"),
    )


@app.route("/student/<path:sid>")
@teacher_only
def student(sid):
    return student_page(sid, False)


@app.route("/me")
@login_required
def me():
    if current_user.role == "teacher":
        return redirect(url_for("index"))
    return student_page(current_user.sid, True)


@app.route("/me/password", methods=["POST"])
@login_required
def change_own_password():
    verify_csrf()
    if current_user.role != "student":
        abort(403)
    cur_pw = request.form.get("current_password", "").strip()
    new_pw = request.form.get("new_password", "").strip()
    if not db.verify_student_password(current_user.sid, cur_pw):
        return redirect(url_for("me", error="Current password is incorrect."))
    try:
        db.change_student_password(current_user.sid, new_pw)
        return redirect(url_for("me", msg="Password updated successfully."))
    except ValueError as e:
        return redirect(url_for("me", error=str(e)))


if __name__ == "__main__":
    import threading
    import webbrowser

    print(f"\nTeacher login -> username: {TEACHER_USER}   password: {TEACHER_PASS}")
    print("Student logins -> teacher dashboard > 'Student logins' button downloads every ID + password\n")
    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    try:
        from waitress import serve

        print("Serving with Waitress on http://127.0.0.1:5000")
        serve(app, host="127.0.0.1", port=5000, threads=8)
    except ImportError:
        app.run(debug=False, threaded=True)
