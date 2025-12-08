import pandas as pd
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.svm import SVC, LinearSVC
import matplotlib.pyplot as plt

from utils import get_processed_dataset, split_X_y

df = get_processed_dataset()
X, y = split_X_y(df)

model = LinearSVC(
    max_iter=10000000,
    C=5,
    loss='hinge',
)

metrics=[
    'accuracy',
    'precision',
    'recall',
    'f1',
    'roc_auc',
]

model.fit(X, y)
scores = cross_validate(
    model,
    X,
    y,
    scoring=metrics,
    cv=5,
    n_jobs=-1,
)

for metric in metrics:
    print(f"{metric}: {scores['test_' + metric].mean():.4f} ± {scores['test_' + metric].std():.4f}")


from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import RocCurveDisplay
from sklearn.metrics import roc_curve
cv = StratifiedKFold(n_splits=5)
for train_index, test_index in cv.split(X, y):
    # Use SVC with probability=True to be able to plot roc curve
    model = SVC(
        kernel='linear',
        C=5,
        probability=True,
    )

    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    model.fit(X_train, y_train)

    # fpr, tpr, thresholds = roc_curve(y_test, model.decision_function(X_test))
    fpr, tpr, thresholds = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
    roc_data = pd.DataFrame({'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds})
    roc_data.to_csv('roc_curve_data.csv', index=False)

    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
    )

    break


model_coef = pd.Series(model.coef_[0], index=X.columns)
model_coef = model_coef.sort_values(ascending=False, key=abs)
model_coef.to_csv('linear_svc_coefficients.csv')

# Plot the absolute values of the coefficients, but color them red if negative and green if positive
plt.figure(figsize=(10, 6))
colors = model_coef.apply(lambda x: 'red' if x < 0 else 'green').tolist()
model_coef.abs().plot(kind='bar', color=colors)
plt.title('Absolute Values of Model Coefficients')
plt.xlabel('Features')
plt.ylabel('Absolute Coefficient Value')
plt.tight_layout()
plt.show()

