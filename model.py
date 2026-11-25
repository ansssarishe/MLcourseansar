from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
import joblib
import pandas as pd

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=67)

model = RandomForestClassifier(random_state=67).fit(X_train, y_train)
print("accuracy: ", model.score(X_test, y_test))

joblib.dump(model, "model.joblib")


