import pandas as pd
import numpy as np

# 1. Load dataset
df = pd.read_csv("data.csv")

# 2. Remove obvious ID / name columns if present
for col in df.columns:
    if "id" in col.lower() or "name" in col.lower():
        df = df.drop(col, axis=1)

# 3. Convert categorical/text columns to numbers
df = pd.get_dummies(df)

# 4. Handle missing values
df = df.fillna(df.mean())

# 5. Separate features and target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 6. Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 7. Train Logistic Regression model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# 8. Make predictions
y_pred = model.predict(X_test)

# 9. Evaluate model
from sklearn.metrics import confusion_matrix, classification_report

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nAccuracy:", model.score(X_test, y_test))