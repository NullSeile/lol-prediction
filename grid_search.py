import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.inspection import permutation_importance
from sklearn.inspection import PartialDependenceDisplay

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_curve,
)

from sklearn.metrics import auc
from sklearn.model_selection import GridSearchCV
# from riotwatcher import LolWatcher

from utils import get_processed_dataset, split_X_y

df = get_processed_dataset()

API_KEY = ...

# lol = LolWatcher(api_key=API_KEY)
# lol.match_v4.by_id('EUW1', f'NA1_{df['gameId'].iloc[0]}')


# Get game duration from API /lol/match/v5/matches/{matchId}
def get_game_duration(game_id: str) -> int:
    import requests

    url = f"https://europe.api.riotgames.com/lol/match/v5/matches/{game_id}"
    headers = {
        "X-Riot-Token": API_KEY
    }
    response = requests.get(url, headers=headers)
    if response.status_code == 200:
        data = response.json()
        print(data)
        return data['info']['gameDuration']
    else:
        raise Exception(f"Error fetching data for game ID {game_id}: {response.status_code}")



parameter_grids = {
    'Logistic Regression': (
        LogisticRegression(max_iter=1000), {
            'C': [1, 5, 10, 15, 20],
            'penalty': ['l2'],
        }
    ),
    'SVM Linear': (
        LinearSVC(), {
            'C': [0.001, 0.01, 1, 5, 10],
        }
    ),
    # 'KNN': (
    #     KNeighborsClassifier(), {
    #         'n_neighbors': [10, 11, 15, 20],
    #     }
    # ),
    # 'Random Forest': (
    #     RandomForestClassifier(), {
    #         'n_estimators': [50, 100, 200],
    #         'max_depth': [None, 10, 20, 30],
    #     }
    # ),
    # 'Gradient Boosting': (
    #     GradientBoostingClassifier(), {
    #         'n_estimators': [50, 100, 200],
    #         'max_depth': [None, 10, 20, 30],
    #     }
    # ),
    'SVM': (
       SVC(probability=True), {
           'C': [0.001, 0.01, 1, 5, 10],
           'kernel': ['linear', 'rbf'],
       }
    ),
}

X, y = split_X_y(df)

models = {}
for model_name, (model, param_grid) in parameter_grids.items():
    print(model_name)

    grid_search = GridSearchCV(
        model, param_grid, n_jobs=-1, cv=5,
        scoring=['accuracy', 'precision', 'recall', 'f1'],
        refit='accuracy',
        return_train_score=True,
        verbose=1
    )
    grid_search.fit(X, y)

    models[model_name] = grid_search

    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation accuracy: {grid_search.best_score_:.5f}")
    # Print all scoring results
    cv_results = pd.DataFrame(grid_search.cv_results_)
    scoring_metrics = ['mean_test_accuracy', 'mean_test_precision', 'mean_test_recall', 'mean_test_f1']
    for metric in scoring_metrics:
        best_index = grid_search.best_index_
        print(f"{metric}: {cv_results.loc[best_index, metric]:.5f}")

    print()


# model_coef = pd.Series(model.coef_[0], index=X.columns)
# model_coef = model_coef.sort_values(ascending=False, key=abs)
# # print("Model coefficients:")
# # print(model_coef)
#
# # Plot the absolute values of the coefficients, but color them red if negative and green if positive
# plt.figure(figsize=(10, 6))
# colors = model_coef.apply(lambda x: 'red' if x < 0 else 'green').tolist()
# model_coef.abs().plot(kind='bar', color=colors)
# plt.title('Absolute Values of Model Coefficients')
# plt.xlabel('Features')
# plt.ylabel('Absolute Coefficient Value')
# plt.tight_layout()
# plt.show()
