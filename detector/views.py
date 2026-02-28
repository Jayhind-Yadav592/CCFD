from django.shortcuts import render
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import os

# Model train karo ek baar
def train_model():
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'creditcard.csv'))
    df_sample = df.sample(n=50000, random_state=42)
    X = df_sample.drop('Class', axis=1)
    y = df_sample['Class']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X_train_sm, y_train_sm)
    return rf

model = train_model()

def index(request):
    result = None
    if request.method == 'POST':
        try:
            features = [float(request.POST.get(f'V{i}', 0)) for i in range(1, 29)]
            amount = float(request.POST.get('Amount', 0))
            time = float(request.POST.get('Time', 0))
            input_data = np.array([[time] + features + [amount]])
            prediction = model.predict(input_data)[0]
            result = 'FRAUD DETECTED! 🚨' if prediction == 1 else 'Normal Transaction ✅'
        except Exception as e:
            result = f'Error: {str(e)}'
    return render(request, 'detector/index.html', {'result': result})