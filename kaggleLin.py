

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


train = pd.read_csv("/kaggle/input/YOUR_DATASET/train.csv")
test = pd.read_csv("/kaggle/input/YOUR_DATASET/test.csv")

# change target column here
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
    ("regressor", LinearRegression())
])



X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)



model.fit(X_train, y_train)


preds = model.predict(X_val)

rmse = np.sqrt(mean_squared_error(y_val, preds))
print("Validation RMSE:", rmse)


model.fit(X, y)

test_preds = model.predict(test)



submission = pd.DataFrame({
    "Id": test["Id"],
    "target": test_preds
})

submission.to_csv("submission.csv", index=False)

print("Submission file created!")