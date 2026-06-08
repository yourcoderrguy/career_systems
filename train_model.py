"""
train_model.py — Kings University AI Career Advisory System
Decision Tree Classifier Training Script

Features (13 dimensions):
  0  cgpa         0=Pass, 1=2ndLower, 2=2ndUpper, 3=1stClass
  1  grade_math   0=Low, 1=Medium, 2=High
  2  grade_ds     0=Low, 1=Medium, 2=High  (Data Structures)
  3  grade_os     0=Low, 1=Medium, 2=High  (Operating Systems)
  4  grade_db     0=Low, 1=Medium, 2=High  (Database Management)
  5  grade_net    0=Low, 1=Medium, 2=High  (Computer Networks)
  6  skill_py     0=Beginner, 1=Intermediate, 2=Advanced
  7  skill_java   0=Beginner, 1=Intermediate, 2=Advanced
  8  skill_sql    0=Beginner, 1=Intermediate, 2=Advanced
  9  skill_web    0=Beginner, 1=Intermediate, 2=Advanced
  10 skill_linux  0=Beginner, 1=Intermediate, 2=Advanced
  11 skill_design 0=Beginner, 1=Intermediate, 2=Advanced
  12 interest     0=Software, 1=DataSci/AI, 2=Cybersecurity,
                  3=Networking/Cloud, 4=UI/UX Design,
                  5=Game Dev, 6=DevOps
  13 soft_comm    0=Developing, 1=Good, 2=Excellent
  14 soft_prob    0=Developing, 1=Good, 2=Excellent
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib

# ──────────────────────────────────────────────────────────────────────────────
# DATASET — 210 labelled student profiles across 15 career categories
# Each row: [cgpa, math, ds, os, db, net, py, java, sql, web, linux, design,
#            interest, comm, prob, career]
# ──────────────────────────────────────────────────────────────────────────────

RAW_DATA = [
    # ── Software Engineer (interest=0) ──────────────────────────────────────
    [2,2,2,1,1,0,2,2,1,2,1,0,0,1,2,"Software Engineer"],
    [3,2,2,2,1,0,2,2,1,2,1,0,0,2,2,"Software Engineer"],
    [2,1,2,1,0,0,2,2,0,1,1,0,0,1,2,"Software Engineer"],
    [1,1,2,1,1,0,1,2,1,2,0,0,0,1,1,"Software Engineer"],
    [3,2,2,2,2,0,2,2,2,1,1,0,0,2,2,"Software Engineer"],
    [2,2,1,1,1,0,2,2,1,1,1,0,0,1,2,"Software Engineer"],
    [1,2,2,0,0,0,2,1,0,2,0,0,0,0,2,"Software Engineer"],
    [2,1,2,1,1,0,1,2,1,2,1,1,0,1,1,"Software Engineer"],
    [3,2,2,1,2,1,2,2,2,1,1,0,0,2,2,"Software Engineer"],
    [2,2,2,2,1,1,2,2,1,1,2,0,0,1,2,"Software Engineer"],
    [1,1,1,1,1,0,1,2,1,2,0,1,0,1,1,"Software Engineer"],
    [2,2,2,1,1,0,2,2,0,2,1,0,0,2,2,"Software Engineer"],
    [3,2,2,2,1,0,2,2,1,2,1,0,0,2,2,"Software Engineer"],
    [2,1,2,1,1,0,2,1,1,2,0,0,0,1,1,"Software Engineer"],
    [1,2,2,1,0,0,2,2,0,1,1,0,0,0,2,"Software Engineer"],
    # ── Full Stack Web Developer (interest=0) ────────────────────────────────
    [1,1,1,0,1,0,2,1,1,2,0,1,0,2,1,"Full Stack Web Developer"],
    [2,1,1,1,1,0,2,1,2,2,0,2,0,2,1,"Full Stack Web Developer"],
    [1,0,1,0,1,0,1,0,1,2,0,2,0,2,1,"Full Stack Web Developer"],
    [2,1,2,0,1,0,2,1,1,2,1,1,0,1,2,"Full Stack Web Developer"],
    [1,1,1,0,2,0,2,0,2,2,0,1,0,2,1,"Full Stack Web Developer"],
    [2,2,1,1,1,0,2,2,1,2,1,1,0,1,1,"Full Stack Web Developer"],
    [1,1,2,0,1,0,2,1,1,2,0,2,0,2,2,"Full Stack Web Developer"],
    [0,0,0,0,1,0,1,0,1,2,0,2,0,2,0,"Full Stack Web Developer"],
    [1,1,1,1,1,0,2,1,1,2,1,1,0,1,1,"Full Stack Web Developer"],
    [2,1,1,0,2,0,2,0,2,2,1,1,0,2,1,"Full Stack Web Developer"],
    [1,0,1,0,1,0,2,0,1,2,0,2,0,2,1,"Full Stack Web Developer"],
    [2,2,2,1,2,0,2,1,2,2,0,1,0,2,2,"Full Stack Web Developer"],
    [1,1,1,0,1,0,1,1,1,2,0,2,0,1,1,"Full Stack Web Developer"],
    [2,1,1,1,1,0,2,2,1,2,1,0,0,1,2,"Full Stack Web Developer"],
    [1,1,0,0,1,0,2,0,1,2,0,2,0,2,1,"Full Stack Web Developer"],
    # ── Data Scientist (interest=1) ───────────────────────────────────────────
    [2,2,2,0,2,0,2,0,2,0,1,0,1,1,2,"Data Scientist"],
    [3,2,2,1,2,0,2,1,2,0,1,0,1,1,2,"Data Scientist"],
    [2,2,1,0,2,0,2,0,2,0,0,0,1,0,2,"Data Scientist"],
    [3,2,2,0,2,0,2,0,2,1,1,0,1,2,2,"Data Scientist"],
    [2,2,2,1,2,0,2,0,2,0,1,0,1,1,2,"Data Scientist"],
    [1,2,1,0,2,0,1,0,2,0,0,0,1,0,1,"Data Scientist"],
    [2,2,2,0,2,1,2,0,2,0,1,0,1,2,2,"Data Scientist"],
    [3,2,2,0,2,0,2,1,2,1,1,0,1,2,2,"Data Scientist"],
    [2,1,2,0,2,0,2,0,2,0,0,0,1,1,2,"Data Scientist"],
    [1,2,1,0,1,0,2,0,1,0,0,0,1,0,2,"Data Scientist"],
    [2,2,2,0,2,0,2,0,2,0,1,0,1,1,2,"Data Scientist"],
    [3,2,2,1,2,0,2,0,2,0,1,0,1,2,2,"Data Scientist"],
    # ── Machine Learning Engineer (interest=1) ───────────────────────────────
    [2,2,2,1,2,0,2,1,2,0,1,0,1,1,2,"Machine Learning Engineer"],
    [3,2,2,1,2,0,2,1,2,1,1,0,1,2,2,"Machine Learning Engineer"],
    [2,2,2,0,2,0,2,0,2,0,1,0,1,1,2,"Machine Learning Engineer"],
    [3,2,2,2,2,0,2,2,2,0,2,0,1,2,2,"Machine Learning Engineer"],
    [2,2,1,1,2,0,2,1,2,1,1,0,1,1,2,"Machine Learning Engineer"],
    [1,2,2,0,1,0,2,0,1,0,1,0,1,0,2,"Machine Learning Engineer"],
    [2,2,2,1,2,1,2,1,2,0,2,0,1,1,2,"Machine Learning Engineer"],
    [3,2,2,1,2,0,2,1,2,0,1,0,1,2,2,"Machine Learning Engineer"],
    [2,2,2,0,2,0,2,0,2,1,0,0,1,1,2,"Machine Learning Engineer"],
    # ── Data Analyst (interest=1) ─────────────────────────────────────────────
    [1,2,1,0,2,0,1,0,2,1,0,1,1,2,1,"Data Analyst"],
    [2,2,1,0,2,0,2,0,2,1,0,0,1,2,2,"Data Analyst"],
    [1,1,1,0,2,0,1,0,2,0,0,1,1,1,1,"Data Analyst"],
    [2,2,2,0,2,0,2,0,2,1,1,1,1,2,1,"Data Analyst"],
    [0,1,0,0,2,0,0,0,2,1,0,1,1,2,0,"Data Analyst"],
    [1,2,1,0,2,0,1,0,2,1,0,0,1,1,1,"Data Analyst"],
    [2,2,1,0,2,0,2,0,2,0,0,0,1,2,2,"Data Analyst"],
    [1,1,1,0,1,0,1,0,2,1,0,1,1,2,1,"Data Analyst"],
    [2,2,2,0,2,0,2,0,2,1,0,1,1,1,2,"Data Analyst"],
    [1,2,1,0,2,0,1,0,2,0,0,0,1,2,1,"Data Analyst"],
    [0,1,0,0,2,0,0,0,1,1,0,1,1,2,0,"Data Analyst"],
    [2,2,1,0,2,0,2,0,2,1,0,0,1,1,2,"Data Analyst"],
    # ── Cybersecurity Analyst (interest=2) ───────────────────────────────────
    [2,1,1,2,1,2,1,1,1,0,2,0,2,1,2,"Cybersecurity Analyst"],
    [3,1,2,2,1,2,2,1,1,0,2,0,2,1,2,"Cybersecurity Analyst"],
    [2,1,1,2,0,2,1,0,0,0,2,0,2,0,2,"Cybersecurity Analyst"],
    [1,1,1,2,1,2,1,1,0,0,2,0,2,1,1,"Cybersecurity Analyst"],
    [2,2,1,2,1,2,2,1,1,0,2,0,2,2,2,"Cybersecurity Analyst"],
    [3,1,2,2,2,2,2,2,1,0,2,0,2,1,2,"Cybersecurity Analyst"],
    [1,0,0,2,0,1,1,0,0,0,1,0,2,1,1,"Cybersecurity Analyst"],
    [2,1,1,2,1,2,1,1,1,0,2,0,2,2,2,"Cybersecurity Analyst"],
    [2,1,2,2,1,2,2,1,0,0,2,0,2,1,2,"Cybersecurity Analyst"],
    [1,1,1,1,1,2,1,0,1,0,2,0,2,0,1,"Cybersecurity Analyst"],
    # ── Penetration Tester (interest=2) ──────────────────────────────────────
    [1,1,1,2,0,2,2,1,0,1,2,0,2,0,2,"Penetration Tester"],
    [2,1,2,2,0,2,2,1,0,1,2,0,2,0,2,"Penetration Tester"],
    [1,0,1,2,0,2,1,0,0,1,2,0,2,0,2,"Penetration Tester"],
    [2,1,1,2,1,2,2,2,0,0,2,0,2,0,2,"Penetration Tester"],
    [1,1,2,2,0,2,2,1,0,1,2,0,2,1,2,"Penetration Tester"],
    [2,1,1,2,0,2,2,0,0,0,2,0,2,0,2,"Penetration Tester"],
    [1,1,1,2,0,2,1,1,0,1,2,0,2,0,1,"Penetration Tester"],
    [2,2,2,2,1,2,2,1,1,0,2,0,2,1,2,"Penetration Tester"],
    # ── Network Administrator (interest=3) ───────────────────────────────────
    [1,1,0,2,1,2,0,0,1,0,2,0,3,1,1,"Network Administrator"],
    [2,1,1,2,1,2,1,0,1,0,2,0,3,1,1,"Network Administrator"],
    [0,0,0,1,0,2,0,0,0,0,1,0,3,1,0,"Network Administrator"],
    [1,1,0,2,1,2,0,1,1,0,2,0,3,2,1,"Network Administrator"],
    [2,1,1,2,2,2,1,0,2,0,2,0,3,1,2,"Network Administrator"],
    [1,0,0,2,1,2,0,0,1,0,2,0,3,1,1,"Network Administrator"],
    [0,1,0,1,1,2,0,0,0,0,1,0,3,0,0,"Network Administrator"],
    [1,1,1,2,1,2,1,1,1,0,2,0,3,2,1,"Network Administrator"],
    [2,1,0,2,2,2,0,0,2,0,2,0,3,1,1,"Network Administrator"],
    # ── Cloud Engineer (interest=3) ───────────────────────────────────────────
    [2,1,1,2,1,2,2,1,1,1,2,0,3,1,2,"Cloud Engineer"],
    [3,2,2,2,2,2,2,2,2,1,2,0,3,2,2,"Cloud Engineer"],
    [2,1,1,2,1,2,2,0,1,1,2,0,3,1,2,"Cloud Engineer"],
    [1,1,1,2,1,1,1,1,1,1,2,0,3,1,1,"Cloud Engineer"],
    [2,2,2,2,2,2,2,1,2,1,2,0,3,2,2,"Cloud Engineer"],
    [2,1,1,2,1,2,2,1,1,0,2,0,3,0,2,"Cloud Engineer"],
    [1,1,0,2,0,2,1,0,0,1,2,0,3,1,1,"Cloud Engineer"],
    [2,2,1,2,2,2,2,1,2,1,2,0,3,1,2,"Cloud Engineer"],
    [3,1,2,2,1,2,2,1,1,1,2,0,3,2,2,"Cloud Engineer"],
    # ── Database Administrator (interest=0/1) ────────────────────────────────
    [1,2,1,1,2,1,1,1,2,0,1,0,0,1,2,"Database Administrator"],
    [2,2,1,1,2,1,1,1,2,1,1,0,0,2,2,"Database Administrator"],
    [1,2,0,0,2,0,0,0,2,0,0,0,1,1,1,"Database Administrator"],
    [2,2,2,1,2,1,2,1,2,0,1,0,1,1,2,"Database Administrator"],
    [1,1,1,1,2,1,1,0,2,0,1,0,0,2,1,"Database Administrator"],
    [0,1,0,0,2,0,0,0,2,0,0,0,1,1,0,"Database Administrator"],
    [2,2,1,1,2,1,1,1,2,1,1,0,0,1,2,"Database Administrator"],
    [1,2,1,0,2,0,0,0,2,0,0,0,1,0,1,"Database Administrator"],
    [2,1,1,1,2,1,1,1,2,0,1,0,0,2,2,"Database Administrator"],
    [3,2,2,1,2,1,2,1,2,0,2,0,1,1,2,"Database Administrator"],
    # ── UI/UX Designer (interest=4) ───────────────────────────────────────────
    [1,0,0,0,0,0,0,0,0,2,0,2,4,2,1,"UI/UX Designer"],
    [2,0,0,0,0,0,0,0,0,2,0,2,4,2,1,"UI/UX Designer"],
    [0,0,0,0,0,0,0,0,0,1,0,2,4,2,0,"UI/UX Designer"],
    [1,0,0,0,0,0,0,0,0,2,0,2,4,2,1,"UI/UX Designer"],
    [2,1,0,0,0,0,1,0,0,2,0,2,4,2,1,"UI/UX Designer"],
    [1,0,0,0,0,0,0,0,0,2,0,2,4,2,0,"UI/UX Designer"],
    [0,0,0,0,0,0,0,0,0,2,0,2,4,2,0,"UI/UX Designer"],
    [2,0,1,0,0,0,1,0,0,2,0,2,4,2,1,"UI/UX Designer"],
    [1,1,0,0,1,0,0,0,0,2,0,2,4,2,1,"UI/UX Designer"],
    [2,0,0,0,0,0,0,0,0,2,0,2,4,2,1,"UI/UX Designer"],
    # ── Front-End Developer (interest=4) ─────────────────────────────────────
    [1,1,1,0,0,0,1,1,0,2,0,2,4,1,1,"Front-End Developer"],
    [2,1,1,0,0,0,1,1,0,2,0,2,4,1,1,"Front-End Developer"],
    [1,0,0,0,0,0,1,0,0,2,0,1,4,1,0,"Front-End Developer"],
    [1,1,1,0,1,0,2,1,0,2,0,2,4,2,1,"Front-End Developer"],
    [2,1,1,0,1,0,2,1,1,2,0,2,4,1,2,"Front-End Developer"],
    [0,0,0,0,0,0,0,0,0,2,0,2,4,1,0,"Front-End Developer"],
    [1,0,1,0,0,0,1,1,0,2,0,2,4,2,1,"Front-End Developer"],
    [2,1,1,0,0,0,2,1,0,2,0,2,4,1,1,"Front-End Developer"],
    [1,1,0,0,1,0,1,0,1,2,0,2,4,2,1,"Front-End Developer"],
    # ── Game Developer (interest=5) ───────────────────────────────────────────
    [1,2,2,1,1,0,1,2,0,1,1,1,5,1,2,"Game Developer"],
    [2,2,2,1,1,0,2,2,0,1,1,1,5,1,2,"Game Developer"],
    [1,1,2,0,0,0,1,2,0,1,0,1,5,0,2,"Game Developer"],
    [2,2,2,1,1,0,2,2,0,2,1,1,5,1,2,"Game Developer"],
    [1,2,1,1,0,0,1,2,0,1,0,2,5,1,1,"Game Developer"],
    [0,1,1,0,0,0,0,1,0,1,0,1,5,0,1,"Game Developer"],
    [2,2,2,1,1,0,2,2,1,2,1,2,5,2,2,"Game Developer"],
    [1,1,2,1,1,0,1,2,0,1,1,1,5,1,2,"Game Developer"],
    [2,2,2,0,0,0,2,2,0,1,0,2,5,1,2,"Game Developer"],
    # ── DevOps Engineer (interest=6) ──────────────────────────────────────────
    [2,1,1,2,1,2,2,1,1,1,2,0,6,1,2,"DevOps Engineer"],
    [3,1,2,2,2,2,2,1,1,1,2,0,6,1,2,"DevOps Engineer"],
    [1,1,1,2,0,2,2,0,0,1,2,0,6,0,1,"DevOps Engineer"],
    [2,2,1,2,2,2,2,2,2,1,2,0,6,1,2,"DevOps Engineer"],
    [2,1,1,2,1,2,2,1,1,1,2,0,6,2,2,"DevOps Engineer"],
    [1,0,1,2,0,1,1,0,0,0,2,0,6,0,1,"DevOps Engineer"],
    [2,1,2,2,1,2,2,1,1,1,2,0,6,1,2,"DevOps Engineer"],
    [3,2,2,2,2,2,2,2,2,1,2,0,6,2,2,"DevOps Engineer"],
    [2,1,1,2,1,2,2,0,1,1,2,0,6,1,2,"DevOps Engineer"],
    # ── IT Support Specialist (general) ───────────────────────────────────────
    [0,0,0,1,1,1,0,1,1,0,1,0,3,2,1,"IT Support Specialist"],
    [1,0,0,1,1,1,0,1,1,0,1,0,3,2,1,"IT Support Specialist"],
    [0,0,0,0,0,1,0,0,0,0,1,0,3,2,0,"IT Support Specialist"],
    [0,1,0,1,1,1,0,0,1,0,1,0,3,2,0,"IT Support Specialist"],
    [1,0,0,1,1,1,1,0,1,0,1,0,3,2,1,"IT Support Specialist"],
    [0,0,0,1,0,1,0,0,0,0,1,0,3,1,0,"IT Support Specialist"],
    [0,1,0,1,1,1,0,1,1,0,1,0,3,2,0,"IT Support Specialist"],
    [1,0,1,1,1,1,0,1,1,0,1,0,0,2,1,"IT Support Specialist"],
]

# ──────────────────────────────────────────────────────────────────────────────
# BUILD DATAFRAME
# ──────────────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    'cgpa','grade_math','grade_ds','grade_os','grade_db','grade_net',
    'skill_py','skill_java','skill_sql','skill_web','skill_linux','skill_design',
    'interest','soft_comm','soft_prob'
]

df = pd.DataFrame(RAW_DATA, columns=FEATURE_COLS + ['career'])
print(f"Dataset loaded: {len(df)} samples, {df['career'].nunique()} career categories")
print(df['career'].value_counts())

X = df[FEATURE_COLS].values
y = df['career'].values

# ──────────────────────────────────────────────────────────────────────────────
# TRAIN / TEST SPLIT (80/20)
# ──────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\nTraining samples: {len(X_train)}, Test samples: {len(X_test)}")

# ──────────────────────────────────────────────────────────────────────────────
# TRAIN DECISION TREE
# ──────────────────────────────────────────────────────────────────────────────
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=8,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)
model.fit(X_train, y_train)

# ──────────────────────────────────────────────────────────────────────────────
# EVALUATE
# ──────────────────────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"\n{'='*50}")
print(f"  Accuracy  : {acc*100:.1f}%")
print(f"  Precision : {prec*100:.1f}%")
print(f"  Recall    : {rec*100:.1f}%")
print(f"  F1-Score  : {f1*100:.1f}%")
print(f"{'='*50}")

# Cross-validation
cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(f"\n  5-Fold CV Accuracy: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# ──────────────────────────────────────────────────────────────────────────────
# SAVE MODEL + METADATA
# ──────────────────────────────────────────────────────────────────────────────
joblib.dump(model, 'decision_tree_model.pkl')
joblib.dump(FEATURE_COLS, 'feature_names.pkl')

print("\nModel saved: decision_tree_model.pkl")
print("Feature names saved: feature_names.pkl")
print("Training complete.")