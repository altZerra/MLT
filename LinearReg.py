import pandas as pd
import numpy as np

# 1 Load dataset
df = pd.read_csv("data.csv")

# 2 Remove obvious ID columns if present
for col in df.columns:
    if "id" in col.lower() or "name" in col.lower():
        df = df.drop(col, axis=1)

# 3 Convert categorical/text columns to numeric
df = pd.get_dummies(df)

# 4 Handle missing values
df = df.fillna(df.mean())

# 5 Separate features and target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 6 Split dataset
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.2,random_state=42)

# 7 Train model
from sklearn.linear_model import LinearRegression
model = LinearRegression()

model.fit(X_train,y_train)

# 8 Prediction
y_pred = model.predict(X_test)

# 9 Evaluation
from sklearn.metrics import mean_squared_error, r2_score

print("MSE:",mean_squared_error(y_test,y_pred))
print("R2 Score:",r2_score(y_test,y_pred))