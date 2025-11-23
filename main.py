import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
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

df = pd.read_csv('./high_diamond_ranked_10min.csv')
#print(df[['blueTotalGold', 'redTotalGold']].describe())
#print(df.columns)


# Only one dragon/herald could have spawned in 10 minutes
df['blueDragonAdvantage'] = df['blueDragons'] - df['redDragons']
df['blueHeraldAdvantage'] = df['blueHeralds'] - df['redHeralds']
df = df.drop(columns=[
    'blueDragons',
    'redDragons',
    'blueHeralds',
    'redHeralds',
])

df = df.drop(columns=[
    'gameId',

    # Same as dragons+heralds
    'blueEliteMonsters',
    'redEliteMonsters',

    # Can get the same info from blue team
    'redFirstBlood',
    'redGoldDiff',
    'redExperienceDiff',

    # Same as total experience
    'blueAvgLevel',
    'redAvgLevel',

    # Same as total minions killed
    'blueCSPerMin', 
    'redCSPerMin',

    # Same as total gold
    'blueGoldPerMin',
    'redGoldPerMin',
])


print(len(df.columns))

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
    'blueTotalGold',
    # 'blueAvgLevel',
    'blueTotalExperience',
    'blueTotalMinionsKilled',
    'blueTotalJungleMinionsKilled',
    'blueGoldDiff',
    'blueExperienceDiff',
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
    'redTotalGold',
    # 'redAvgLevel',
    'redTotalExperience',
    'redTotalMinionsKilled',
    'redTotalJungleMinionsKilled',
    # 'redGoldDiff',
    # 'redExperienceDiff',
    # 'redCSPerMin',
    # 'redGoldPerMin'
]

def mostrar_correlacio(df):
    sns.PairGrid(
    df,
    vars=[
        # 'blueWins',
        # 'blueDragonAdvantage',
        # 'blueHeraldAdvantage',
        # 'blueWardsPlaced',
        # 'blueWardsDestroyed',
        # 'blueFirstBlood',
        'blueKills',
        'blueDeaths',
        'blueAssists',
        'blueTowersDestroyed',
        'blueTotalGold',
        'blueTotalExperience',
        'blueTotalMinionsKilled',
        # 'blueTotalJungleMinionsKilled',
        'blueGoldDiff',
        'blueExperienceDiff',
    ],
    hue='blueWins'
    ).map_diag(sns.histplot).map_offdiag(sns.scatterplot).add_legend()
    plt.show()
#mostrar_correlacio(df)


# Eliminar outliers

for col in df.columns.tolist():
    val = df[col].mean() + 3 * df[col].std()
    df.loc[df[col] > val, col] = int(round(val)) ## DONA WARNING SI NO ES FA INT()

# Normalitzar

def z_score_all_but_target(df: pd.DataFrame) -> pd.DataFrame:
    cols = df.columns.tolist()
    cols.remove("blueWins")
    df[cols] = (df[cols] - df[cols].mean()) / df[cols].std()
    return df

df = z_score_all_but_target(df)
df = df.dropna()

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
    #'SVM': (
    #    SVC(probability=True), {
    #        'C': [0.01, 1, 5],
    #        'kernel': ['linear', 'rbf', 'poly', 'sigmoid'],
    #    }
    #),
}

def split_X_y(df: pd.DataFrame):
    X = df.drop(columns=["blueWins"])
    y = df["blueWins"]
    return X, y

X, y = split_X_y(df)

models = {}
for model_name, (model, param_grid) in parameter_grids.items():
    grid_search = GridSearchCV(
        model, param_grid, n_jobs=-1, cv=5,
        scoring=['accuracy', 'precision', 'recall', 'f1'], 
        refit='accuracy',
        return_train_score=True,
        verbose=1
    )    
    grid_search.fit(X, y)

    models[model_name] = grid_search

    
    print(model_name)
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation accuracy: {grid_search.best_score_:.5f}")

    