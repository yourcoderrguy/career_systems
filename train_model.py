import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
import joblib

# 1. Upgraded Dataset matching Chapter 4 exactly
data = {
    'Grade_DS':   [2, 1, 0, 2, 1, 0, 2, 1], # Data Structures (0=Low, 1=Medium, 2=High)
    'Grade_OS':   [2, 1, 0, 1, 2, 0, 2, 1], # Operating Systems
    'Skill_Py':   [2, 1, 0, 2, 0, 1, 2, 1], # Python
    'Skill_Java': [1, 2, 0, 1, 2, 0, 0, 2], # Java
    'Skill_SQL':  [2, 1, 0, 0, 2, 1, 2, 1], # SQL
    'Interest':   [1, 0, 2, 1, 0, 2, 1, 0], # 0=Software, 1=Data/AI, 2=Security
    'Career': ['Data Scientist', 'Software Engineer', 'Cybersecurity Analyst', 'Machine Learning Engineer', 'Database Administrator', 'Network Administrator', 'Data Analyst', 'Software Engineer']
}

df = pd.DataFrame(data)
X = df[['Grade_DS', 'Grade_OS', 'Skill_Py', 'Skill_Java', 'Skill_SQL', 'Interest']]
y = df['Career']

# 2. Train the Decision Tree
model = DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)
model.fit(X.values, y) # .values prevents the strict feature-name error!

# 3. Save the Model
joblib.dump(model, 'decision_tree_model.pkl')
print("SUCCESS: Model trained and saved perfectly!")