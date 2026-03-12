import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

train = pd.read_csv("/kaggle/input/YOUR_DATASET/train.csv")
test = pd.read_csv("/kaggle/input/YOUR_DATASET/test.csv")

TARGET = "target"

X = train.drop(TARGET, axis=1)
y = train[TARGET]

num_cols = X.select_dtypes(include=['int64','float64']).columns
cat_cols = X.select_dtypes(include=['object']).columns

num_transformer = SimpleImputer(strategy="median")

cat_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", num_transformer, num_cols),
        ("cat", cat_transformer, cat_cols)
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train, y_train)

preds = model.predict(X_val)

accuracy = accuracy_score(y_val, preds)
print("Validation Accuracy:", accuracy)

model.fit(X, y)

test_preds = model.predict(test)

submission = pd.DataFrame({
    "Id": test["Id"],
    "target": test_preds
})

submission.to_csv("submission.csv", index=False)