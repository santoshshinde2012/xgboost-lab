"""Your first XGBoost model, start to finish. Run it with: python examples/first_model.py

The question: can we tell a harmful breast tumor from a harmless one, using 30
measurements of its cells? The data comes with scikit-learn, so nothing is downloaded.
"""

import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# 1. Load the data. X holds the measurements, y holds the answers (1 = harmless, 0 = harmful).
X, y = load_breast_cancer(return_X_y=True, as_frame=True)

# 2. Split the rows into three groups: 60% to learn from, 20% to decide when to stop, and
#    20% for the final exam. The model never sees the exam rows while it is learning.
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
X_train, X_valid, y_train, y_valid = train_test_split(
    X_rest, y_rest, test_size=0.25, random_state=0, stratify=y_rest)

# 3. Describe the model, then train it.
model = xgb.XGBClassifier(
    n_estimators=2000,         # allow up to 2,000 trees...
    early_stopping_rounds=50,  # ...but stop once 50 in a row bring no improvement
    learning_rate=0.05,        # let each tree make only a small correction
)
model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)

# 4. Give it the final exam, and compare it with always guessing the most common answer.
correct = (model.predict(X_test) == y_test).sum()
always_guess = max((y_test == 0).sum(), (y_test == 1).sum())
print(f"Trees used:            {model.best_iteration + 1}")
print(f"XGBoost got right:     {correct} of {len(y_test)}")
print(f"Guessing would get:    {always_guess} of {len(y_test)}")
