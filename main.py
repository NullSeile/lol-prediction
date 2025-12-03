import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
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

df = pd.read_csv('./high_diamond_ranked_10min.csv')
# print(df[['blueTotalGold', 'redTotalGold']].describe())
# print(df.columns)


# Only one dragon/herald could have spawned in 10 minutes
df['blueDragonAdvantage'] = df['blueDragons'] - df['redDragons']
df['blueHeraldAdvantage'] = df['blueHeralds'] - df['redHeralds']
df = df.drop(columns=[
    'blueDragons',
    'redDragons',
    'blueHeralds',
    'redHeralds',
])

print(df.head())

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


df = df[[
    # 'gameId',
    'blueWins',

    'blueDragonAdvantage',
    'blueHeraldAdvantage',

    'blueWardsPlaced',
    'blueWardsDestroyed',
    'blueFirstBlood',
    'blueKills',
    'blueDeaths',
    'blueAssists',
    # 'blueEliteMonsters',
    # 'blueDragons', # Transform into -1, 0, 1 for blue dragon, no dragon, red dragon
    # 'blueHeralds', # Transform into -1, 0, 1 for blue herald, no herald, red herald
    'blueTowersDestroyed',
    # 'blueTotalGold',
    # 'blueAvgLevel',
    # 'blueTotalExperience',
    'blueTotalMinionsKilled',
    'blueTotalJungleMinionsKilled',
    # 'blueGoldDiff',
    # 'blueExperienceDiff',
    # 'blueCSPerMin',
    # 'blueGoldPerMin',

    'redWardsPlaced',
    'redWardsDestroyed',
    # 'redFirstBlood',
    'redKills',
    'redDeaths',
    'redAssists',
    # 'redEliteMonsters',
    # 'redDragons',
    # 'redHeralds',
    'redTowersDestroyed',
    # 'redTotalGold',
    # 'redAvgLevel',
    # 'redTotalExperience',
    'redTotalMinionsKilled',
    'redTotalJungleMinionsKilled',
    # 'redGoldDiff',
    # 'redExperienceDiff',
    # 'redCSPerMin',
    # 'redGoldPerMin'
]]

# get_game_duration(df['gameId'].iloc[0])
# exit()
# df = df.drop(columns=[
#     'gameId',
#
#     'blueWardsPlaced',
#     'blueWardsDestroyed',
#     'blueFirstBlood',
#     'blueKills',
#     'blueDeaths',
#     'blueAssists',
#     'blueEliteMonsters',
#     #'blueDragons', # Transform into -1, 0, 1 for blue dragon, no dragon, red dragon
#     #'blueHeralds', # Transform into -1, 0, 1 for blue herald, no herald, red herald
#     'blueTowersDestroyed',
#     'blueTotalGold',
#     # 'blueAvgLevel',
#     'blueTotalExperience',
#     'blueTotalMinionsKilled',
#     'blueTotalJungleMinionsKilled',
#     'blueGoldDiff',
#     'blueExperienceDiff',
#     'blueCSPerMin',
#     # 'blueGoldPerMin',
#
#     'redWardsPlaced',
#     'redWardsDestroyed',
#     'redFirstBlood',
#     'redKills',
#     'redDeaths',
#     'redAssists',
#     'redEliteMonsters',
#     #'redDragons',
#     #'redHeralds',
#     'redTowersDestroyed',
#     'redTotalGold',
#     # 'redAvgLevel',
#     'redTotalExperience',
#     'redTotalMinionsKilled',
#     'redTotalJungleMinionsKilled',
#     'redGoldDiff',
#     'redExperienceDiff',
#     'redCSPerMin',
#     # 'redGoldPerMin'
#
#     'blueDragonAdvantage',
#     'blueHeraldAdvantage'
# ])
# df = df.drop(columns=[
#     'gameId',
#
#     # Same as dragons+heralds
#     'blueEliteMonsters',
#     'redEliteMonsters',
#
#     # Can get the same info from blue team
#     'redFirstBlood',
#     'redGoldDiff',
#     'redExperienceDiff',
#
#     # Same as total experience
#     'blueAvgLevel',
#     'redAvgLevel',
#
#     # Same as total minions killed
#     'blueCSPerMin',
#     'redCSPerMin',
#
#     # Same as total gold
#     # 'blueGoldPerMin',
#     # 'redGoldPerMin',
#
#     # Experiments
#     # 'blueGoldDiff',
#     # 'blueTotalGold',
#     # 'redTotalGold',
#
#     # 'blueExperienceDiff',
#     # 'blueTotalExperience',
#     # 'redTotalExperience',
# ])


# corr = df.corrwith(df["blueTotalGold"]).abs()
# Var_Corr = df.corr()
# # plot the heatmap and annotation on it
# sns.heatmap(
#     Var_Corr,
#     xticklabels=Var_Corr.columns,
#     yticklabels=Var_Corr.columns,
#     center=0,
#     cmap='vlag',
#     annot=False
# )
# plt.show()
#
# exit()

# def mostrar_correlacio(df):
#     sns.PairGrid(
#         df,
#         vars=[
#             # 'blueWins',
#             # 'blueDragonAdvantage',
#             # 'blueHeraldAdvantage',
#             # 'blueWardsPlaced',
#             # 'blueWardsDestroyed',
#             # 'blueFirstBlood',
#             'blueKills',
#             'blueDeaths',
#             'blueAssists',
#             'blueTowersDestroyed',
#             'blueTotalGold',
#             'blueTotalExperience',
#             'blueTotalMinionsKilled',
#             # 'blueTotalJungleMinionsKilled',
#             'blueGoldDiff',
#             'blueExperienceDiff',
#         ],
#         hue='blueWins'
#     ).map_diag(sns.histplot).map_offdiag(sns.scatterplot).add_legend()
#     plt.show()
#
#
# mostrar_correlacio(df)

# Eliminar outliers
for col in df.columns.tolist():
    val_max = df[col].mean() + 3 * df[col].std()
    val_min = df[col].mean() - 3 * df[col].std()
    df.loc[df[col] > val_max, col] = int(round(val_max))  # DONA WARNING SI NO ES FA INT()
    df.loc[df[col] < val_min, col] = int(round(val_min))  # DONA WARNING SI NO ES FA INT



# Normalitzar
def z_score_all_but_target(df: pd.DataFrame) -> pd.DataFrame:
    cols = df.columns.tolist()
    # cols.remove("blueWins")
    df[cols] = (df[cols] - df[cols].mean()) / df[cols].std()
    return df


df = z_score_all_but_target(df)


# print(df.isna().sum())
# df = df.dropna()

# Seleccio del model

parameter_grids = {
    'Logistic Regression': (
        LogisticRegression(max_iter=1000), {
            'C': [1, 5, 10, 15, 20],
            'penalty': ['l2'],
        }
    ),
    'KNN': (
        KNeighborsClassifier(), {
            'n_neighbors': [10, 11, 15, 20],
        }
    ),
    'Random Forest': (
        RandomForestClassifier(), {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
        }
    ),
    'Gradient Boosting': (
        GradientBoostingClassifier(), {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
        }
    ),
    'SVM': (
       SVC(probability=True), {
           'C': [0.0001, 0.001, 0.01, 1, 5, 10],
           'kernel': ['linear', 'rbf'],
       }
    ),
}

def split_X_y(df: pd.DataFrame):
    X = df.drop(columns=["blueWins"])
    y = df["blueWins"]
    return X, y


X, y = split_X_y(df)
# model = SVC(C=0.001, kernel='linear')
# model = LogisticRegression(max_iter=1000, C=20, penalty='l2')
# model.fit(X, y)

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
    print()

# exit()

model_coef = pd.Series(model.coef_[0], index=X.columns)
model_coef = model_coef.sort_values(ascending=False, key=abs)
# print("Model coefficients:")
# print(model_coef)

# Plot the absolute values of the coefficients, but color them red if negative and green if positive
plt.figure(figsize=(10, 6))
colors = model_coef.apply(lambda x: 'red' if x < 0 else 'green').tolist()
model_coef.abs().plot(kind='bar', color=colors)
plt.title('Absolute Values of Model Coefficients')
plt.xlabel('Features')
plt.ylabel('Absolute Coefficient Value')
plt.tight_layout()
plt.show()



_ = [
    # 'gameId',
    'blueWins',

    'blueWardsPlaced',
    'blueWardsDestroyed',
    'blueFirstBlood',
    'blueKills',
    'blueDeaths',
    'blueAssists',
    # 'blueEliteMonsters',
    # 'blueDragons', # Transform into -1, 0, 1 for blue dragon, no dragon, red dragon
    # 'blueHeralds', # Transform into -1, 0, 1 for blue herald, no herald, red herald
    'blueTowersDestroyed',
    # 'blueTotalGold',
    # 'blueAvgLevel',
    # 'blueTotalExperience',
    'blueTotalMinionsKilled',
    'blueTotalJungleMinionsKilled',
    # 'blueGoldDiff',
    # 'blueExperienceDiff',
    # 'blueCSPerMin',
    # 'blueGoldPerMin',

    'redWardsPlaced',
    'redWardsDestroyed',
    # 'redFirstBlood',
    'redKills',
    'redDeaths',
    'redAssists',
    # 'redEliteMonsters',
    # 'redDragons',
    # 'redHeralds',
    'redTowersDestroyed',
    # 'redTotalGold',
    # 'redAvgLevel',
    # 'redTotalExperience',
    'redTotalMinionsKilled',
    'redTotalJungleMinionsKilled',
    # 'redGoldDiff',
    # 'redExperienceDiff',
    # 'redCSPerMin',
    # 'redGoldPerMin'
]

