import subprocess
import sys

# ── Auto-install required libraries ──────────────────────────────────────────
required = ['pandas', 'numpy', 'seaborn', 'matplotlib', 'scikit-learn']
for package in required:
    subprocess.check_call([sys.executable, "-m", "pip", "install", package, "-q"])

# ── Imports ───────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

print("✅ All libraries installed and imported successfully!\n")

# ── Load Dataset ──────────────────────────────────────────────────────────────
df = pd.read_csv("Titanic-Dataset.csv")
print(f"Dataset loaded — Shape: {df.shape}\n")

# ── Data Preprocessing ────────────────────────────────────────────────────────
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df.drop('Cabin', axis=1, inplace=True)
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)
df.drop(['Name', 'Ticket', 'PassengerId'], axis=1, inplace=True)

print("✅ Preprocessing complete!\n")

# ── Features & Target ─────────────────────────────────────────────────────────
X = df.drop('Survived', axis=1)
y = df['Survived']

# ── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples : {X_train.shape[0]}")
print(f"Testing  samples : {X_test.shape[0]}\n")

# ── Model Training ────────────────────────────────────────────────────────────
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ── Evaluation ────────────────────────────────────────────────────────────────
print("=" * 45)
print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print("=" * 45)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived']))

# ── Visualisation 1: Survival Count ──────────────────────────────────────────
plt.figure(figsize=(6, 4))
sns.countplot(x='Survived', data=df, palette='Set2')
plt.title("Survival Count", fontsize=14, fontweight='bold')
plt.xticks([0, 1], ['Not Survived', 'Survived'])
plt.xlabel("Survival Status")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# ── Visualisation 2: Survival Rate by Gender ─────────────────────────────────
plt.figure(figsize=(6, 4))
sns.barplot(x='Sex', y='Survived', data=df, palette='Set2')
plt.title("Survival Rate by Gender", fontsize=14, fontweight='bold')
plt.xticks([0, 1], ['Male', 'Female'])
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.tight_layout()
plt.show()

print("\n✅ Done! All outputs displayed successfully.")
