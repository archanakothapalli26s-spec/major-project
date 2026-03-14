# major-project
customer churn prediction in telecom industry
"""
Customer Churn Prediction - Flask Backend
Accepts any CSV file, auto-detects columns, trains a Random Forest model,
and returns predictions with risk scores and reasons.
"""

import os
import io
import json
import traceback
import datetime
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_jwt_extended import JWTManager, create_access_token, jwt_required, get_jwt_identity
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.impute import SimpleImputer

app = Flask(__name__)
CORS(app)

# ── Database & Auth Config ─────────────────────────────────────────────────────
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///churn_guard.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['JWT_SECRET_KEY'] = 'churn-guard-ultra-secret-key-2026' # Change in production
app.config['JWT_ACCESS_TOKEN_EXPIRES'] = datetime.timedelta(days=1)

db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
jwt = JWTManager(app)

# ── Models ────────────────────────────────────────────────────────────────────
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)

    def set_password(self, password):
        self.password_hash = bcrypt.generate_password_hash(password).decode('utf-8')

    def check_password(self, password):
        return bcrypt.check_password_hash(self.password_hash, password)

    def to_dict(self):
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "created_at": self.created_at.isoformat()
        }

# Initialize database
with app.app_context():
    db.create_all()

# ── Candidate column name mappings ─────────────────────────────────────────────
CHURN_ALIASES     = ['churn', 'churned', 'customer_churn', 'churn_flag', 'left', 'exited', 'attrition_flag']
ID_ALIASES        = ['customerid', 'customer_id', 'id', 'cust_id', 'customernumber', 'rowid']
TENURE_ALIASES    = ['tenure', 'months_as_customer', 'subscription_months', 'length_of_service', 'account_length']
CHARGES_ALIASES   = ['monthlycharges', 'monthly_charges', 'monthly charge', 'totalspend', 'total_spend', 'estimatedsalary', 'balance']
CONTRACT_ALIASES  = ['contract', 'contracttype', 'contract_length', 'contractlength', 'subscriptiontype', 'subscription_type']

def _find_col(df_cols_lower, aliases):
    for a in aliases:
        for c in df_cols_lower:
            if a == c.lower().replace(' ', '').replace('_', ''):
                return c
    return None

def _find_churn_col(df):
    cols_lower = {c.lower().replace(' ', '').replace('_', ''): c for c in df.columns}
    for alias in CHURN_ALIASES:
        if alias in cols_lower:
            return cols_lower[alias]
    # Fallback: binary column with only 0/1 or Yes/No
    for col in df.columns:
        unique = df[col].dropna().unique()
        cleaned = set(str(v).strip().lower() for v in unique)
        if cleaned <= {'0', '1', 'yes', 'no', 'true', 'false', 'y', 'n'}:
            return col
    return None

def _encode_churn(series):
    mapping = {'yes': 1, 'no': 0, 'true': 1, 'false': 0, 'y': 1, 'n': 0, '1': 1, '0': 0}
    def _convert(v):
        s = str(v).strip().lower()
        return mapping.get(s, int(float(s)) if s.replace('.', '').isdigit() else 0)
    return series.apply(_convert)

def _build_feature_matrix(df, cat_cols, num_cols, encoders=None, scaler=None, imputer=None, fit=True):
    df = df.copy()

    # Impute missing values
    if fit:
        imputer = SimpleImputer(strategy='most_frequent')
        df[cat_cols + num_cols] = imputer.fit_transform(df[cat_cols + num_cols])
    else:
        df[cat_cols + num_cols] = imputer.transform(df[cat_cols + num_cols])

    # Encode categoricals
    if fit:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    else:
        for col in cat_cols:
            le = encoders[col]
            # Handle unseen labels gracefully
            df[col] = df[col].astype(str).apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col])

    X = df[cat_cols + num_cols].values

    # Scale numeric
    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    return X, encoders, scaler, imputer

def _churn_reason(row, feature_importance, feature_names, cat_cols, encoders):
    """Generate human-readable churn risk reasons for a customer."""
    reasons = []

    col_map = {c.lower().replace(' ', '').replace('_', ''): c for c in feature_names}

    def get_val(alias_list):
        for alias in alias_list:
            if alias in col_map:
                return row.get(col_map[alias])
        return None

    tenure = get_val(TENURE_ALIASES)
    charges = get_val(CHARGES_ALIASES)
    contract = get_val(CONTRACT_ALIASES)

    # Tenure check
    if tenure is not None:
        try:
            t = float(tenure)
            if t < 6:
                reasons.append("Very new customer (tenure < 6 months) — high dropout risk")
            elif t < 12:
                reasons.append("Short tenure (< 1 year) — still in early loyalty phase")
        except:
            pass

    # Monthly charges
    if charges is not None:
        try:
            c = float(charges)
            if c > 80:
                reasons.append(f"High monthly charges (${c:.0f}) — price sensitivity risk")
        except:
            pass

    # Contract type
    if contract is not None:
        s = str(contract).lower()
        if 'month' in s:
            reasons.append("Month-to-month contract — low commitment, easy to leave")
        elif 'one' in s or '1' in s:
            reasons.append("One-year contract — moderate retention")

    # Support calls
    sc_col = col_map.get('supportcalls') or col_map.get('numofcomplains')
    if sc_col:
        try:
            sc = float(row.get(sc_col, 0))
            if sc > 3:
                reasons.append(f"High support call volume ({int(sc)} calls) — dissatisfaction signal")
        except:
            pass

    # Payment delay
    pd_col = col_map.get('paymentdelay')
    if pd_col:
        try:
            pd_val = float(row.get(pd_col, 0))
            if pd_val > 10:
                reasons.append(f"Payment delay of {int(pd_val)} days — financial distress indicator")
        except:
            pass

    if not reasons:
        reasons.append("Multiple behavioral patterns indicate elevated churn risk")

    return reasons

def process_csv_and_predict(file_bytes):
    """Core ML pipeline: load → detect → train or infer → predict."""

    # ── Load CSV ───────────────────────────────────────────────────────────────
    try:
        df = pd.read_csv(io.BytesIO(file_bytes), encoding='utf-8')
    except Exception:
        df = pd.read_csv(io.BytesIO(file_bytes), encoding='latin-1')

    df.columns = df.columns.str.strip()
    original_df = df.copy()
    n_rows = len(df)

    if n_rows < 5:
        raise ValueError("CSV must contain at least 5 rows of data.")

    # ── Detect churn column ────────────────────────────────────────────────────
    churn_col = _find_churn_col(df)

    # ── Identify ID-like column ────────────────────────────────────────────────
    id_col = None
    for alias in ID_ALIASES:
        for c in df.columns:
            if alias in c.lower().replace(' ', '').replace('_', ''):
                id_col = c
                break

    # ── Split feature types ────────────────────────────────────────────────────
    drop_cols = ([churn_col] if churn_col else []) + ([id_col] if id_col else [])
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

    cat_cols = [c for c in feature_df.columns if feature_df[c].dtype == object or feature_df[c].nunique() <= 10]
    num_cols = [c for c in feature_df.columns if c not in cat_cols]

    if not cat_cols and not num_cols:
        raise ValueError("No usable feature columns found in the CSV.")

    # ── Supervised path (churn label exists) ──────────────────────────────────
    if churn_col:
        y = _encode_churn(df[churn_col])
        X, encoders, scaler, imputer = _build_feature_matrix(feature_df, cat_cols, num_cols, fit=True)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))

        probs = model.predict_proba(X)[:, 1]
        preds = (probs >= 0.5).astype(int)

    else:
        # Unsupervised path: use heuristics to score churn risk
        X, encoders, scaler, imputer = _build_feature_matrix(feature_df, cat_cols, num_cols, fit=True)
        model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)

        # Create pseudo-labels with heuristics
        pseudo_labels = np.zeros(n_rows)
        risk_scores = np.zeros(n_rows)

        for i, (_, row) in enumerate(feature_df.iterrows()):
            score = 0.0
            col_map = {c.lower().replace(' ', '').replace('_', ''): c for c in feature_df.columns}

            for alias in TENURE_ALIASES:
                for c in col_map:
                    if alias in c:
                        try:
                            t = float(row.get(col_map[c], 24))
                            if t < 6: score += 0.3
                            elif t < 12: score += 0.15
                        except: pass

            for alias in CHARGES_ALIASES:
                for c in col_map:
                    if alias in c:
                        try:
                            ch = float(row.get(col_map[c], 50))
                            if ch > 80: score += 0.2
                        except: pass

            for alias in CONTRACT_ALIASES:
                for c in col_map:
                    if alias in c:
                        try:
                            ct = str(row.get(col_map[c], '')).lower()
                            if 'month' in ct: score += 0.3
                        except: pass

            risk_scores[i] = min(score, 1.0)
            pseudo_labels[i] = 1 if score >= 0.4 else 0

        model.fit(X, pseudo_labels)
        raw_probs = model.predict_proba(X)[:, 1]
        # Blend model score + heuristic
        probs = np.clip(0.6 * raw_probs + 0.4 * risk_scores, 0, 1)
        preds = (probs >= 0.5).astype(int)
        y = pseudo_labels
        acc = None

    # ── Build per-customer results ─────────────────────────────────────────────
    feature_names = cat_cols + num_cols
    fi = model.feature_importances_ if hasattr(model, 'feature_importances_') else np.ones(len(feature_names))

    customers = []
    for i, (idx, row) in enumerate(original_df.iterrows()):
        cid = str(row.get(id_col, i + 1)) if id_col else str(i + 1)
        prob = float(round(probs[i] * 100, 2))
        is_churn = bool(preds[i])

        if prob >= 75:
            risk = "High"
        elif prob >= 45:
            risk = "Medium"
        else:
            risk = "Low"

        reasons = _churn_reason(row.to_dict(), fi, feature_names, cat_cols, encoders) if is_churn else []

        rec = {
            "id": cid,
            "churn": is_churn,
            "probability": prob,
            "risk": risk,
            "reasons": reasons,
        }

        # Include a few key feature values for display
        col_map = {c.lower().replace(' ', '').replace('_', ''): c for c in original_df.columns}
        for alias, label in [
            (TENURE_ALIASES, "Tenure"),
            (CHARGES_ALIASES, "Monthly Spend"),
            (CONTRACT_ALIASES, "Contract"),
        ]:
            for a in alias:
                norm = a.lower().replace(' ', '').replace('_', '')
                if norm in col_map:
                    rec[label] = str(row.get(col_map[norm], 'N/A'))
                    break

        customers.append(rec)

    # ── Summary stats ──────────────────────────────────────────────────────────
    total    = len(customers)
    churned  = int(sum(1 for c in customers if c['churn']))
    active   = total - churned
    rate     = round((churned / total) * 100, 1)

    high     = int(sum(1 for c in customers if c['risk'] == 'High'))
    medium   = int(sum(1 for c in customers if c['risk'] == 'Medium'))
    low      = int(sum(1 for c in customers if c['risk'] == 'Low'))

    # Top feature importances
    fi_sorted = sorted(zip(feature_names, fi.tolist()), key=lambda x: x[1], reverse=True)
    top_features = [{"feature": f, "importance": round(v * 100, 1)} for f, v in fi_sorted[:8]]

    # Contract churn breakdown (if contract col present)
    contract_breakdown = {}
    c_col_actual = _find_col(original_df.columns, CONTRACT_ALIASES)
    if c_col_actual:
        for _, row in original_df.iterrows():
            ct = str(row.get(c_col_actual, 'Unknown'))
            if ct not in contract_breakdown:
                contract_breakdown[ct] = {"total": 0, "churned": 0}
            contract_breakdown[ct]["total"] += 1
        for i, (_, row) in enumerate(original_df.iterrows()):
            ct = str(row.get(c_col_actual, 'Unknown'))
            if preds[i] == 1:
                contract_breakdown[ct]["churned"] += 1

    # Churn rate by tenure bucket
    tenure_col_actual = _find_col(original_df.columns, TENURE_ALIASES)
    tenure_buckets = {}
    if tenure_col_actual:
        for i, (_, row) in enumerate(original_df.iterrows()):
            try:
                t = float(row.get(tenure_col_actual, 0))
                if t < 6:      bucket = "0-6m"
                elif t < 12:   bucket = "6-12m"
                elif t < 24:   bucket = "12-24m"
                elif t < 48:   bucket = "24-48m"
                else:          bucket = "48m+"
            except:
                bucket = "Unknown"
            if bucket not in tenure_buckets:
                tenure_buckets[bucket] = {"total": 0, "churned": 0}
            tenure_buckets[bucket]["total"] += 1
            if preds[i] == 1:
                tenure_buckets[bucket]["churned"] += 1

    # Probability Distribution for Histogram
    # Ensure 'probs' is available and convert to percentage for histogram range
    probabilities_percent = probs * 100
    counts, bins = np.histogram(probabilities_percent, bins=10, range=(0, 100))
    prob_dist = [{"bin": f"{int(bins[i])}-{int(bins[i+1])}%", "count": int(counts[i])} for i in range(len(counts))]

    return {
        "summary": {
            "total_customers": total,
            "churned_customers": churned,
            "active_customers": active,
            "churn_rate": rate,
            "model_accuracy": round(acc * 100, 1) if acc else None,
            "risk_breakdown": {"High": high, "Medium": medium, "Low": low},
        },
        "customers": sorted(customers, key=lambda x: x['probability'], reverse=True),
        "prob_dist": prob_dist,
        "top_features": top_features,
        "contract_breakdown": [
            {"contract": k, "total": v["total"], "churned": v["churned"],
             "rate": round((v["churned"] / v["total"]) * 100, 1) if v["total"] else 0}
            for k, v in contract_breakdown.items()
        ],
        "tenure_breakdown": [
            {"bucket": k, "total": v["total"], "churned": v["churned"],
             "rate": round((v["churned"] / v["total"]) * 100, 1) if v["total"] else 0}
            for k, v in sorted(tenure_buckets.items())
        ],
    }


@app.route('/api/predict', methods=['POST'])
@jwt_required()
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded. Send a CSV as multipart/form-data with key 'file'."}), 400

    f = request.files['file']
    if not f.filename.lower().endswith('.csv'):
        return jsonify({"error": "Only CSV files are accepted."}), 400

    try:
        file_bytes = f.read()
        result = process_csv_and_predict(file_bytes)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/api/register', methods=['POST'])
def register():
    data = request.get_json()
    username = data.get('username')
    email = data.get('email')
    password = data.get('password')

    if not username or not email or not password:
        return jsonify({"error": "Missing required fields"}), 400

    if User.query.filter_by(username=username).first():
        return jsonify({"error": "Username already exists"}), 400

    if User.query.filter_by(email=email).first():
        return jsonify({"error": "Email already exists"}), 400

    new_user = User(username=username, email=email)
    new_user.set_password(password)
    db.session.add(new_user)
    db.session.commit()

    return jsonify({"message": "User registered successfully"}), 201


@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    username = data.get('username')
    password = data.get('password')

    user = User.query.filter_by(username=username).first()
    if user and user.check_password(password):
        access_token = create_access_token(identity=str(user.id))
        return jsonify({
            "access_token": access_token,
            "user": user.to_dict()
        }), 200

    return jsonify({"error": "Invalid username or password"}), 401


@app.route('/api/aggregate_analysis', methods=['GET'])
@jwt_required()
def aggregate_analysis():
    """
    Scans the project directory and 'major project' folder for CSV files,
    merges them, and returns a unified dashboard result.
    """
    all_dfs = []
    found_files = []

    # Directories to scan
    dirs_to_scan = [
        os.getcwd(),
        os.path.join(os.getcwd(), 'major project')
    ]

    for d in dirs_to_scan:
        if not os.path.exists(d):
            continue
        for f in os.listdir(d):
            if f.lower().endswith('.csv') and 'sample' not in f.lower():
                path = os.path.join(d, f)
                try:
                    # Read only first 10000 rows to keep it responsive if files are huge
                    df = pd.read_csv(path, nrows=10000)
                    if not df.empty:
                        all_dfs.append(df)
                        found_files.append(f)
                except Exception as e:
                    print(f"Error reading {f}: {e}")

    if not all_dfs:
        # Fallback to sample if no other files found
        sample_path = os.path.join(os.getcwd(), 'sample_telecom_customers.csv')
        if os.path.exists(sample_path):
            all_dfs.append(pd.read_csv(sample_path))
            found_files.append('sample_telecom_customers.csv')
    
    if not all_dfs:
        return jsonify({"error": "No CSV data files found in project folders."}), 404

    try:
        # Combine all dataframes
        combined_df = pd.concat(all_dfs, ignore_index=True, sort=False)
        
        # Convert to bytes to reuse existing process_csv_and_predict logic
        # though it's better to refactor, this is faster for now.
        output = io.BytesIO()
        combined_df.to_csv(output, index=False)
        result = process_csv_and_predict(output.getvalue())
        
        result['merged_files'] = found_files
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "message": "ChurnGuard AI Backend is running"})


if __name__ == '__main__':
    app.run(debug=True, port=5000)

