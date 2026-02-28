==========================================================
  CREDIT CARD FRAUD DETECTION - FRAUDGUARD AI
  Proposed Algorithm: SMOTE-RF (SMOTE + Random Forest)
  Web Framework: Django 5.2
==========================================================

----------------------------------------------------------
PROJECT OVERVIEW
----------------------------------------------------------
This project detects fraudulent credit card transactions
using a machine learning model (SMOTE-RF) deployed as a
real-time Django web application called "FraudGuard AI".

Dataset link: https://www.kaggle.com/datasets/creditcard.csv

----------------------------------------------------------
PROJECT STRUCTURE
----------------------------------------------------------
fraud_detection_project/
│
├── analyze.py            --> Data analysis & visualization
├── model.py              --> ML model training & comparison
├── requirements.txt      --> Required Python libraries
├── manage.py             --> Django project manager
│
├── fraud_web/
│   ├── settings.py       --> Django settings
│   └── urls.py           --> URL configuration
│
├── detector/
│   ├── views.py          --> ML model + prediction logic
│   └── templates/
│       └── detector/
│           └── index.html --> Web UI (Bootstrap 5)
│
├── fraud_vs_normal.png   --> Graph: Class distribution
├── confusion_matrix.png  --> Graph: Model comparison
└── comparison.png        --> Graph: AUC score comparison

----------------------------------------------------------
DATASET REQUIRED
----------------------------------------------------------
Download dataset from Kaggle (FREE):
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Save file as: creditcard.csv
Place it in: fraud_detection_project/ folder

----------------------------------------------------------
STEP 1 - INSTALL LIBRARIES
----------------------------------------------------------
Open terminal in project folder and run:

  pip install -r requirements.txt

Wait for all libraries to install (5-10 minutes).

----------------------------------------------------------
STEP 2 - RUN DATA ANALYSIS
----------------------------------------------------------
Run this command to see data analysis and graphs:

  python analyze.py

Output:
- Dataset shape: (284807, 31)
- Fraud vs Normal count
- Saves: fraud_vs_normal.png

----------------------------------------------------------
STEP 3 - TRAIN ML MODELS
----------------------------------------------------------
Run this command to train and compare both models:

  python model.py

Output:
- SMOTE balancing done
- Logistic Regression results (AUC: 0.877)
- Random Forest SMOTE-RF results (AUC: 0.794)
- Saves: confusion_matrix.png
- Saves: comparison.png

Note: Takes 2-3 minutes to complete.

----------------------------------------------------------
STEP 4 - RUN DJANGO WEB APP
----------------------------------------------------------
Run these commands one by one:

  python manage.py migrate
  python manage.py runserver

Then open browser and go to:
  http://127.0.0.1:8000

Note: First load takes 1-2 minutes (model training).

----------------------------------------------------------
HOW TO USE THE WEB APP
----------------------------------------------------------
1. Open http://localhost:8000 in browser
2. You will see "FraudGuard AI" dashboard
3. Enter transaction details:
   - Time: seconds elapsed (e.g. 0)
   - Amount: transaction amount (e.g. 149.62)
   - V1 to V28: PCA feature values (default 0)
4. Click "Detect Fraud" button
5. Result will show:
   - "Normal Transaction" (green) = Legitimate
   - "FRAUD DETECTED!" (red) = Fraudulent

----------------------------------------------------------
TEST WITH FRAUD TRANSACTION
----------------------------------------------------------
To test fraud detection, enter these values:
  Time   = 406
  Amount = 0.00
  V1     = -2.3122
  V2     = 1.9519
  V3     = -1.6085
  V4     = 3.9979
  V5     = -0.5220
  V6     = -1.4265
  V7     = -2.5374
  V8     = 1.3919
  V9     = -2.7700
  V10    = -2.7722
  V11    = 3.2020
  V12    = -2.8992
  V13    = -0.5950
  V14    = -4.2895
  V15    = 0.3898
  V16    = -1.1407
  V17    = -2.8300
  V18    = -0.0168
  V19    = 0.4160
  V20    = 0.1264
  V21    = 0.5176
  V22    = -0.0357
  V23    = -0.3700
  V24    = 0.1370
  V25    = 0.5173
  V26    = 0.4017
  V27    = -0.0581
  V28    = 0.0651

Expected Result: FRAUD DETECTED!

----------------------------------------------------------
ALGORITHM EXPLANATION (SMOTE-RF)
----------------------------------------------------------
Problem: Only 0.17% transactions are fraud (imbalanced!)

Solution - SMOTE-RF:
  Step 1: Load dataset (284,807 transactions)
  Step 2: Split 80% train / 20% test
  Step 3: Apply SMOTE on training data
          (generates synthetic fraud samples)
  Step 4: Train Random Forest (50 trees)
  Step 5: Predict on test data
  Step 6: Show result in web app

Result Comparison:
  Logistic Regression --> 100 false alarms
  SMOTE-RF (Proposed) --> only 2 false alarms (98% better!)

----------------------------------------------------------
REQUIREMENTS
----------------------------------------------------------
  Python    : 3.10+
  Django    : 5.2.11
  pandas    : 2.3.3
  numpy     : 2.2.6
  scikit-learn : 1.7.2
  imbalanced-learn : 0.14.1
  matplotlib : 3.10.8
  seaborn   : 0.13.2

----------------------------------------------------------
CONTACT & SUBMISSION INFO
----------------------------------------------------------
Algorithm Name  : SMOTE-RF
Dataset         : ULB Credit Card Fraud (Kaggle)
Web Framework   : Django 5.2 + Bootstrap 5
Research Paper  : See Credit_Card_Fraud_Detection_FINAL.pdf

==========================================================