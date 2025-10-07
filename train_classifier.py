# train_classifier.py
import pandas as pd
import glob
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

# load all csvs under data/
files = glob.glob("data/*.csv")
if not files:
    raise RuntimeError("No collected CSV files in data/. Run collect_gestures.py first.")

dfs = [pd.read_csv(f, header=None) for f in files]
df = pd.concat(dfs, ignore_index=True)

# last column is label
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# basic shuffle/split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=150, random_state=42)
clf.fit(X_train, y_train)
print("Train acc:", clf.score(X_train, y_train))
print("Test acc:", clf.score(X_test, y_test))

os.makedirs("models", exist_ok=True)
joblib.dump(clf, "gesture_model.joblib")
print("Saved model to gesture_model.joblib")
