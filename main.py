import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('./high_diamond_ranked_10min.csv')
print(df.describe())
print(df.columns)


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

