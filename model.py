import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Screen pe show nahi, sirf save karega
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE

# Data load
df = pd.read_csv('creditcard.csv')
X = df.drop('Class', axis=1)
y = df['Class']

# Sirf 50000 rows use karo - fast hoga
df_sample = df.sample(n=50000, random_state=42)
X = df_sample.drop('Class', axis=1)
y = df_sample['Class']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# SMOTE
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print("SMOTE done!")

# Model 1 - Logistic Regression
lr = LogisticRegression(max_iter=2000)
lr.fit(X_train_sm, y_train_sm)
lr_pred = lr.predict(X_test)
lr_auc = roc_auc_score(y_test, lr_pred)
print("\n--- Logistic Regression ---")
print(classification_report(y_test, lr_pred))
print("AUC Score:", lr_auc)

# Model 2 - Random Forest (fast version)
rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
rf.fit(X_train_sm, y_train_sm)
rf_pred = rf.predict(X_test)
rf_auc = roc_auc_score(y_test, rf_pred)
print("\n--- Random Forest (Proposed) ---")
print(classification_report(y_test, rf_pred))
print("AUC Score:", rf_auc)

# Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.heatmap(confusion_matrix(y_test, lr_pred),
            annot=True, fmt='d', ax=axes[0], cmap='Blues')
axes[0].set_title('Logistic Regression')
sns.heatmap(confusion_matrix(y_test, rf_pred),
            annot=True, fmt='d', ax=axes[1], cmap='Greens')
axes[1].set_title('Random Forest (Proposed)')
plt.savefig('confusion_matrix.png')
print("Confusion matrix saved!")

# Comparison Chart
models = ['Logistic Regression', 'Random Forest']
aucs = [lr_auc, rf_auc]
plt.figure(figsize=(6,4))
bars = plt.bar(models, aucs, color=['blue', 'green'])
plt.title('AUC Score Comparison')
plt.ylabel('AUC Score')
plt.ylim(0.0, 1.0)  # 0 se 1 tak
for bar, auc in zip(bars, aucs):
    plt.text(bar.get_x() + bar.get_width()/2, 
             bar.get_height() + 0.01, 
             f'{auc:.3f}', ha='center')
plt.savefig('comparison.png')
print("Comparison chart saved!")