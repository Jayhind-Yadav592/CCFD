import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset load karo
df = pd.read_csv('creditcard.csv')

# Basic info
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nFraud vs Normal transactions:")
print(df['Class'].value_counts())

# Graph 1 - Fraud vs Normal
plt.figure(figsize=(6,4))
sns.countplot(x='Class', data=df)
plt.title('Fraud vs Normal Transactions')
plt.xlabel('0 = Normal, 1 = Fraud')
plt.ylabel('Count')
plt.savefig('fraud_vs_normal.png')
plt.show()
print("Graph save ho gaya!")