import pandas as pd
from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.svm import SVC, LinearSVC
import matplotlib.pyplot as plt

from utils import get_processed_dataset, split_X_y

df = get_processed_dataset()
X, y = split_X_y(df)

model = LinearSVC(
    max_iter=10000,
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
    cv=5
)

for metric in metrics:
    print(f"{metric}: {scores['test_' + metric].mean():.4f} ± {scores['test_' + metric].std():.4f}")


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

