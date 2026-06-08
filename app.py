"""
app.py — Kings University AI Career Advisory System
Flask Backend API Server

Architecture: Decoupled Three-Tier
  Tier 1: HTML/Bootstrap frontend (templates/index.html)
  Tier 2: This Flask application layer
  Tier 3: Scikit-learn Decision Tree model (decision_tree_model.pkl)
"""

from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import joblib
import numpy as np
import sqlite3
import hashlib
import os
from datetime import datetime

app = Flask(__name__)
app.secret_key = os.urandom(24)

# ──────────────────────────────────────────────────────────────────────────────
# LOAD MODEL ON STARTUP
# ──────────────────────────────────────────────────────────────────────────────
try:
    model = joblib.load('decision_tree_model.pkl')
    feature_names = joblib.load('feature_names.pkl')
    print("Model loaded successfully.")
    print(f"  Classes: {list(model.classes_)}")
    print(f"  Features: {len(feature_names)} dimensions")
except Exception as e:
    print(f"STARTUP ERROR loading model: {e}")
    model = None
    feature_names = []

# ──────────────────────────────────────────────────────────────────────────────
# DATABASE INITIALISATION
# ──────────────────────────────────────────────────────────────────────────────
DB_PATH = 'career_system.db'

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        department TEXT,
        password_hash TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS assessment_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id TEXT NOT NULL,
        career TEXT NOT NULL,
        confidence REAL NOT NULL,
        inputs TEXT NOT NULL,
        alternatives TEXT,
        assessed_at TEXT DEFAULT CURRENT_TIMESTAMP
    )''')
    conn.commit()
    conn.close()

init_db()

def hash_password(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

def get_db():
    return sqlite3.connect(DB_PATH)

# ──────────────────────────────────────────────────────────────────────────────
# ROUTES — Authentication
# ──────────────────────────────────────────────────────────────────────────────

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/register', methods=['POST'])
def register():
    data = request.get_json()
    name       = data.get('name', '').strip()
    student_id = data.get('student_id', '').strip()
    department = data.get('department', 'Computer Science')
    password   = data.get('password', '')

    if not all([name, student_id, password]):
        return jsonify({'success': False, 'error': 'All fields are required.'})
    if len(password) < 4:
        return jsonify({'success': False, 'error': 'Password must be at least 4 characters.'})

    try:
        conn = get_db()
        conn.execute(
            'INSERT INTO users (student_id, name, department, password_hash) VALUES (?,?,?,?)',
            (student_id, name, department, hash_password(password))
        )
        conn.commit()
        conn.close()
        return jsonify({'success': True})
    except sqlite3.IntegrityError:
        return jsonify({'success': False, 'error': 'Student ID already registered.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/login', methods=['POST'])
def login():
    data = request.get_json()
    student_id = data.get('student_id', '').strip()
    password   = data.get('password', '')

    conn = get_db()
    user = conn.execute(
        'SELECT * FROM users WHERE student_id=? AND password_hash=?',
        (student_id, hash_password(password))
    ).fetchone()
    conn.close()

    if user:
        session['user_id'] = student_id
        session['user_name'] = user[2]
        return jsonify({'success': True, 'name': user[2], 'department': user[3]})
    return jsonify({'success': False, 'error': 'Invalid Student ID or password.'})


@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'success': True})


# ──────────────────────────────────────────────────────────────────────────────
# ROUTES — Prediction
# ──────────────────────────────────────────────────────────────────────────────

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'success': False, 'error': 'ML model not loaded. Run train_model.py first.'})

    try:
        data = request.get_json()

        # 1. Extract and validate all 15 features
        required = [
            'cgpa','grade_math','grade_ds','grade_os','grade_db','grade_net',
            'skill_py','skill_java','skill_sql','skill_web','skill_linux','skill_design',
            'interest','soft_comm','soft_prob'
        ]
        for key in required:
            if key not in data:
                return jsonify({'success': False, 'error': f'Missing field: {key}'})

        # 2. Parse inputs with range validation
        def parse_feature(val, name, lo=0, hi=3):
            v = int(val)
            if not (lo <= v <= hi):
                raise ValueError(f"'{name}' out of range [{lo},{hi}]: got {v}")
            return v

        cgpa        = parse_feature(data['cgpa'],        'cgpa',        0, 3)
        grade_math  = parse_feature(data['grade_math'],  'grade_math',  0, 2)
        grade_ds    = parse_feature(data['grade_ds'],    'grade_ds',    0, 2)
        grade_os    = parse_feature(data['grade_os'],    'grade_os',    0, 2)
        grade_db    = parse_feature(data['grade_db'],    'grade_db',    0, 2)
        grade_net   = parse_feature(data['grade_net'],   'grade_net',   0, 2)
        skill_py    = parse_feature(data['skill_py'],    'skill_py',    0, 2)
        skill_java  = parse_feature(data['skill_java'],  'skill_java',  0, 2)
        skill_sql   = parse_feature(data['skill_sql'],   'skill_sql',   0, 2)
        skill_web   = parse_feature(data['skill_web'],   'skill_web',   0, 2)
        skill_linux = parse_feature(data['skill_linux'], 'skill_linux', 0, 2)
        skill_design= parse_feature(data['skill_design'],'skill_design',0, 2)
        interest    = parse_feature(data['interest'],    'interest',    0, 6)
        soft_comm   = parse_feature(data['soft_comm'],   'soft_comm',   0, 2)
        soft_prob   = parse_feature(data['soft_prob'],   'soft_prob',   0, 2)

        # 3. Assemble feature vector
        features = np.array([[
            cgpa, grade_math, grade_ds, grade_os, grade_db, grade_net,
            skill_py, skill_java, skill_sql, skill_web, skill_linux, skill_design,
            interest, soft_comm, soft_prob
        ]])

        # 4. Primary prediction
        predicted_class = model.predict(features)[0]

        # 5. Probability distribution (genuine — no fakery)
        probabilities = model.predict_proba(features)[0]
        confidence = round(float(max(probabilities)) * 100, 1)

        # 6. Alternative career paths (next 3 highest probability)
        sorted_indices = np.argsort(probabilities)[::-1]
        alternatives = [
            model.classes_[i] for i in sorted_indices[1:4]
            if probabilities[i] > 0.02
        ]

        # 7. Feature importance for explainability
        importance = model.feature_importances_
        factor_data = [
            {'name': feature_names[i], 'importance': round(float(importance[i]), 4), 'value': int(features[0][i])}
            for i in range(len(feature_names))
        ]
        factor_data.sort(key=lambda x: x['importance'], reverse=True)

        # 8. Persist to SQLite
        student_id = session.get('user_id', 'anonymous')
        try:
            import json
            conn = get_db()
            conn.execute(
                'INSERT INTO assessment_logs (student_id, career, confidence, inputs, alternatives) VALUES (?,?,?,?,?)',
                (student_id, predicted_class, confidence, json.dumps(features[0].tolist()), json.dumps(alternatives))
            )
            conn.commit()
            conn.close()
        except Exception as db_err:
            print(f"DB persistence warning: {db_err}")

        # 9. Return full payload
        return jsonify({
            'success': True,
            'career': predicted_class,
            'confidence': confidence,
            'alternatives': alternatives,
            'factors': factor_data[:5],
            'inputs': features[0].tolist(),
            'timestamp': datetime.now().isoformat()
        })

    except ValueError as ve:
        return jsonify({'success': False, 'error': f'Validation error: {str(ve)}'})
    except Exception as e:
        return jsonify({'success': False, 'error': f'Prediction error: {str(e)}'})


# ──────────────────────────────────────────────────────────────────────────────
# ROUTES — History
# ──────────────────────────────────────────────────────────────────────────────

@app.route('/history', methods=['GET'])
def history():
    student_id = session.get('user_id', 'anonymous')
    try:
        conn = get_db()
        rows = conn.execute(
            'SELECT career, confidence, inputs, alternatives, assessed_at FROM assessment_logs WHERE student_id=? ORDER BY id DESC LIMIT 50',
            (student_id,)
        ).fetchall()
        conn.close()
        return jsonify({'success': True, 'logs': [
            {'career': r[0], 'confidence': r[1], 'assessed_at': r[4]} for r in rows
        ]})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


if __name__ == '__main__':
    app.run(debug=True, port=5000)