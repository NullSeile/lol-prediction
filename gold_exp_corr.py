import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

df = pd.read_csv('./high_diamond_ranked_10min.csv')

# target_column = 'blueTotalExperience'
target_column = 'blueTotalGold'

# Only one dragon/herald could have spawned in 10 minutes
df['blueDragonAdvantage'] = df['blueDragons'] - df['redDragons']
df['blueHeraldAdvantage'] = df['blueHeralds'] - df['redHeralds']
df = df.drop(columns=[
    'blueDragons',
    'redDragons',
    'blueHeralds',
    'redHeralds',
])

columns = [
    # 'gameId',
    # 'blueWins',

    # 'blueTotalGold',
    # 'blueTotalExperience',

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
    # 'blueAvgLevel',
    'blueTotalMinionsKilled',
    'blueTotalJungleMinionsKilled',
    # 'blueGoldDiff',
    # 'blueExperienceDiff',
    # 'blueCSPerMin',
    # 'blueGoldPerMin',
]
columns.append(target_column)

df = df[columns]

# Z-score normalization
df = (df - df.mean()) / df.std()

def split_X_y(df: pd.DataFrame):
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


X, y = split_X_y(df)
model = LinearRegression()
model.fit(X, y)

r2_score = cross_val_score(
    model,
    X,
    y,
    scoring='r2',
    cv=5
)

mea_score = cross_val_score(
    model,
    X,
    y,
    # scoring='r2',
    scoring='neg_mean_absolute_error',
    cv=5
)
print(f"R2 score: {r2_score.mean():.4f} ± {r2_score.std():.4f}")
print(f"Mean Absolute Error: {-mea_score.mean():.4f} ± {mea_score.std():.4f}")

sns.histplot(df[target_column], bins=50)
plt.show()

model_coef = pd.Series(model.coef_, index=X.columns)
model_coef = model_coef.sort_values(ascending=False, key=abs)
print("Model coefficients:")
print(model_coef)

