import io
import os
import re
import tempfile
import unittest

_TMP_DIR = tempfile.TemporaryDirectory()
os.environ["EDUPREDICT_DB"] = os.path.join(_TMP_DIR.name, "test.db")

import pandas as pd

import app as app_mod
import core
import db
import train


def extract_csrf(html):
    m = re.search(r'name="_csrf"\s+value="([^"]+)"', html)
    if not m:
        m = re.search(r'meta name="csrf-token" content="([^"]+)"', html)
    assert m, "CSRF token not found in response HTML"
    return m.group(1)


class EduPredictAdvancedTests(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        _TMP_DIR.cleanup()

    def test_01_train_and_explain(self):
        bundle, scored = train.train_bundle("data/students.csv", save_outputs=False)
        self.assertIn("brier", bundle["metrics"])
        self.assertGreaterEqual(bundle["metrics"]["accuracy"], 70.0)
        self.assertIn("Ensemble (Voting)", [c["model"] for c in bundle["compare"]])
        expl = core.build_explainer(bundle)
        self.assertIsNotNone(expl)
        row = scored.iloc[0]
        X1 = bundle["scaler"].transform(scored[bundle["features"]].iloc[[0]])
        why = core.explain(expl, X1, row, bundle["features"])
        self.assertEqual(len(why), len(bundle["features"]))

    def test_02_counterfactual_and_peer(self):
        b = app_mod.state["bundle"]
        _, df = db.get_active_snapshot(db.DB_PATH)
        high_rows = df[df["risk_level"] == "High"]
        self.assertFalse(high_rows.empty)
        row = high_rows.iloc[0]
        row_dict = {f: float(row[f]) for f in b["features"]}
        rec = core.counterfactual_path(row_dict, b, target_risk=30.0)
        self.assertLess(rec["end_risk"], rec["start_risk"])
        self.assertTrue(len(rec["steps"]) > 0)
        peer = core.nearest_safe_peer(row_dict, df, b, own_id=row["_id"])
        self.assertIsNotNone(peer)
        self.assertIn("peer_id", peer)

    def test_03_csrf_and_auth_isolation(self):
        c = app_mod.app.test_client()
        # Unauthenticated access redirects to login
        r = c.get("/")
        self.assertEqual(r.status_code, 302)
        # Missing CSRF rejected
        r = c.post("/login", data={"role": "teacher", "username": app_mod.TEACHER_USER, "password": app_mod.TEACHER_PASS})
        self.assertEqual(r.status_code, 403)
        # Valid teacher login
        page = c.get("/login").get_data(as_text=True)
        csrf = extract_csrf(page)
        r = c.post(
            "/login",
            data={"_csrf": csrf, "role": "teacher", "username": app_mod.TEACHER_USER, "password": app_mod.TEACHER_PASS},
            follow_redirects=True,
        )
        self.assertEqual(r.status_code, 200)
        self.assertIn("Teacher Command Center", r.get_data(as_text=True))

    def test_04_predict_and_interventions_and_longitudinal(self):
        c = app_mod.app.test_client()
        csrf = extract_csrf(c.get("/login").get_data(as_text=True))
        c.post(
            "/login",
            data={"_csrf": csrf, "role": "teacher", "username": app_mod.TEACHER_USER, "password": app_mod.TEACHER_PASS},
        )
        dash = c.get("/").get_data(as_text=True)
        csrf = extract_csrf(dash)

        b = app_mod.state["bundle"]
        payload = {f: b["stats"][f]["q25"] for f in b["features"]}
        payload["target_risk"] = 30
        pr = c.post("/predict", json=payload, headers={"X-CSRF-Token": csrf})
        self.assertEqual(pr.status_code, 200)
        data = pr.get_json()
        self.assertIn("recovery", data)
        self.assertIn("why", data)

        # Bad predict payload returns 400
        bad = c.post("/predict", json={"bad": 1}, headers={"X-CSRF-Token": csrf})
        self.assertEqual(bad.status_code, 400)

        # Log intervention
        iv = c.post(
            "/interventions",
            json={"student_id": "S003", "category": "Academic Tutoring", "action_plan": "Daily 1-on-1 check-in"},
            headers={"X-CSRF-Token": csrf},
        )
        self.assertEqual(iv.status_code, 201)

        # Upload Term 2 snapshot and verify longitudinal drift
        raw_df = pd.read_csv("data/students.csv").head(30).copy()
        raw_df["grade"] = (raw_df["grade"] + 12).clip(0, 100)
        buf = io.BytesIO(raw_df.to_csv(index=False).encode())
        up = c.post(
            "/upload",
            data={"_csrf": csrf, "snapshot_name": "Term 2", "file": (buf, "term2.csv")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(up.status_code, 200)
        self.assertIn("Longitudinal Progress", up.get_data(as_text=True))

        # Student login & profile isolation
        _, df = db.get_active_snapshot(db.DB_PATH)
        sid = str(df.iloc[0]["_id"])
        pw = db.reset_student_password(sid, db_path=db.DB_PATH)
        c.get("/logout")
        sc = app_mod.app.test_client()
        s_csrf = extract_csrf(sc.get("/login").get_data(as_text=True))
        sr = sc.post(
            "/login",
            data={"_csrf": s_csrf, "role": "student", "username": sid, "password": pw},
            follow_redirects=True,
        )
        self.assertEqual(sr.status_code, 200)
        self.assertIn("My Academic Report", sr.get_data(as_text=True))
        # Student cannot access teacher dashboard
        self.assertEqual(sc.get("/").status_code, 302)

        # Student can change own password
        sc_csrf = extract_csrf(sc.get("/me").get_data(as_text=True))
        pw_res = sc.post(
            "/me/password",
            data={"_csrf": sc_csrf, "current_password": pw, "new_password": "newpass123"},
            follow_redirects=True,
        )
        self.assertEqual(pw_res.status_code, 200)
        self.assertIn("Password updated", pw_res.get_data(as_text=True))
        self.assertTrue(db.verify_student_password(sid, "newpass123", db_path=db.DB_PATH))

    def test_05_alerts_settings_and_retrain(self):
        c = app_mod.app.test_client()
        csrf = extract_csrf(c.get("/login").get_data(as_text=True))
        c.post(
            "/login",
            data={"_csrf": csrf, "role": "teacher", "username": app_mod.TEACHER_USER, "password": app_mod.TEACHER_PASS},
        )
        csrf = extract_csrf(c.get("/").get_data(as_text=True))

        # Add custom alert rule
        ar = c.post(
            "/alerts",
            data={"_csrf": csrf, "name": "Low Study", "feature": "study_hours", "op": "<", "threshold": "4", "severity": "Medium"},
            follow_redirects=True,
        )
        self.assertEqual(ar.status_code, 200)
        self.assertIn("Low Study", ar.get_data(as_text=True))

        # Update thresholds & custom batch alias
        sr = c.post(
            "/settings",
            data={"_csrf": csrf, "low_max": "25", "med_max": "55", "alias_Top Performers": "Honors"},
            follow_redirects=True,
        )
        self.assertEqual(sr.status_code, 200)
        self.assertIn("Honors", sr.get_data(as_text=True))

        # In-app retrain with manual k=4
        with open("data/students.csv", "rb") as f:
            rr = c.post(
                "/retrain",
                data={"_csrf": csrf, "k_choice": "4", "snapshot_name": "Retrained 4B", "file": (f, "students.csv")},
                content_type="multipart/form-data",
                follow_redirects=True,
            )
        self.assertEqual(rr.status_code, 200)
        self.assertIn("4 batches", rr.get_data(as_text=True))

    def test_06_encrypted_temp_pw_and_rate_limit_and_schema(self):
        # Verify temp_pw is encrypted at rest in SQLite
        _, df = db.get_active_snapshot(db.DB_PATH)
        sid = str(df.iloc[0]["_id"])
        pw = db.reset_student_password(sid, db_path=db.DB_PATH)
        with db.connect(db.DB_PATH) as conn:
            raw_temp = conn.execute("SELECT temp_pw FROM student_credentials WHERE student_id=?", (sid,)).fetchone()["temp_pw"]
        self.assertTrue(raw_temp.startswith("enc1:"))
        self.assertNotIn(pw, raw_temp)
        logins = dict((x["student_id"], x["password"]) for x in db.get_student_logins([sid], db_path=db.DB_PATH))
        self.assertEqual(logins[sid], pw)

        # Verify login rate limit triggers HTTP 429 after MAX_LOGIN_ATTEMPTS
        c = app_mod.app.test_client()
        app_mod.LOGIN_FAILS.clear()
        csrf = extract_csrf(c.get("/login").get_data(as_text=True))
        for _ in range(app_mod.MAX_LOGIN_ATTEMPTS):
            res = c.post(
                "/login",
                data={"_csrf": csrf, "role": "teacher", "username": "teacher", "password": "wrong"},
                environ_base={"REMOTE_ADDR": "10.0.0.99"},
            )
            self.assertEqual(res.status_code, 200)
        blocked = c.post(
            "/login",
            data={"_csrf": csrf, "role": "teacher", "username": "teacher", "password": "wrong"},
            environ_base={"REMOTE_ADDR": "10.0.0.99"},
        )
        self.assertEqual(blocked.status_code, 429)
        app_mod.LOGIN_FAILS.clear()

        # Verify incompatible snapshot check blocks activation
        c2 = app_mod.app.test_client()
        csrf2 = extract_csrf(c2.get("/login").get_data(as_text=True))
        c2.post(
            "/login",
            data={"_csrf": csrf2, "role": "teacher", "username": app_mod.TEACHER_USER, "password": app_mod.TEACHER_PASS},
        )
        csrf2 = extract_csrf(c2.get("/").get_data(as_text=True))
        alt_df = pd.DataFrame({
            "student_id": ["X1", "X2"],
            "score_a": [80, 40],
            "score_b": [90, 50],
            "batch": ["Top", "Low"],
            "risk_pct": [10.0, 80.0],
            "risk_level": ["Low", "High"],
            "pc1": [0.1, -0.1],
            "pc2": [0.0, 0.0],
        })
        alt_sid = db.save_snapshot("Alt Schema", alt_df, idcol="student_id", set_active=False, features=["score_a", "score_b"], db_path=db.DB_PATH)
        act_res = c2.post(
            "/snapshots/activate",
            data={"_csrf": csrf2, "snapshot_id": str(alt_sid)},
            follow_redirects=True,
        )
        self.assertEqual(act_res.status_code, 200)
        self.assertIn("lacks features required", act_res.get_data(as_text=True))

    def test_07_unique_features_strategies_policy_roi_uncertainty(self):
        b = app_mod.state["bundle"]
        _, df = db.get_active_snapshot(db.DB_PATH)
        self.assertIn("model_spread", df.columns)
        self.assertIn("needs_review", df.columns)

        # 3-Strategy Counterfactuals respecting locked features
        high_rows = df[df["risk_level"] == "High"]
        if not high_rows.empty:
            row_dict = {f: float(high_rows.iloc[0][f]) for f in b["features"]}
            strats = core.counterfactual_strategies(row_dict, b, target_risk=30.0, locked=["grade"])
            self.assertGreaterEqual(len(strats), 1)
            for s in strats:
                for step in s["steps"]:
                    self.assertNotEqual(step["feature"], "grade")
            unc = core.single_uncertainty(row_dict, b)
            self.assertIn("votes", unc)
            self.assertGreaterEqual(len(unc["votes"]), 1)

        # Policy Simulator endpoint & Intervention ROI
        c = app_mod.app.test_client()
        csrf = extract_csrf(c.get("/login").get_data(as_text=True))
        c.post(
            "/login",
            data={"_csrf": csrf, "role": "teacher", "username": app_mod.TEACHER_USER, "password": app_mod.TEACHER_PASS},
        )
        csrf = extract_csrf(c.get("/").get_data(as_text=True))
        pol = c.post(
            "/policy-simulate",
            json={"feature": "attendance", "delta": 15, "filter_feature": "attendance", "filter_op": "<", "filter_val": 80},
            headers={"X-CSRF-Token": csrf},
        )
        self.assertEqual(pol.status_code, 200)
        pdata = pol.get_json()
        self.assertIn("rescued_from_high", pdata)
        self.assertLessEqual(pdata["after"]["avg_risk"], pdata["before"]["avg_risk"])

        # Intervention ROI computation
        sid = str(df.iloc[0]["_id"])
        db.add_intervention(sid, "Attendance Follow-up", "Call parents", risk_at_start=85.0, db_path=db.DB_PATH)
        roi = core.intervention_roi(db.list_interventions(db_path=db.DB_PATH), df)
        self.assertGreaterEqual(roi["tracked_count"], 1)
        self.assertTrue(len(roi["by_category"]) >= 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
