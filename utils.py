import pandas as pd

def get_base_dataset() -> pd.DataFrame:
    df = pd.read_csv('./high_diamond_ranked_10min.csv')

    # Only one dragon/herald could have spawned in 10 minutes
    df['dragonDiff'] = df['blueDragons'] - df['redDragons']
    df['heraldDiff'] = df['blueHeralds'] - df['redHeralds']
    df = df.drop(columns=[
        'blueDragons',
        'redDragons',
        'blueHeralds',
        'redHeralds',
    ])
    df['firstBlood'] = df['blueFirstBlood'] - df['redFirstBlood']
    df = df.drop(columns=[
        'blueFirstBlood',
        'redFirstBlood',
    ])

    df: pd.DataFrame = df[[  # type: ignore
        # 'gameId',
        'blueWins',

        'dragonDiff',
        'heraldDiff',

        'firstBlood',

        'blueWardsPlaced',
        'blueWardsDestroyed',
        # 'blueFirstBlood',
        'blueKills',
        # 'blueDeaths',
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
        # 'redDeaths',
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

    df = df.rename(columns={
        'blueTotalMinionsKilled': 'blueMinions',
        'blueTotalJungleMinionsKilled': 'blueJungleMinions',
        'redTotalMinionsKilled': 'redMinions',
        'redTotalJungleMinionsKilled': 'redJungleMinions',
        'blueTowersDestroyed': 'blueTowers',
        'redTowersDestroyed': 'redTowers',
    })

    return df

def remove_outliers(df: pd.DataFrame) -> pd.DataFrame:
    # Eliminar outliers
    for col in df.columns.tolist():
        val_max = df[col].mean() + 3 * df[col].std()
        val_min = df[col].mean() - 3 * df[col].std()
        df.loc[df[col] > val_max, col] = int(round(val_max))  # DONA WARNING SI NO ES FA INT()
        df.loc[df[col] < val_min, col] = int(round(val_min))  # DONA WARNING SI NO ES FA INT
    return df


def z_score_all_but_target(df: pd.DataFrame) -> pd.DataFrame:
    cols = df.columns.tolist()
    cols.remove("blueWins")
    df[cols] = (df[cols] - df[cols].mean()) / df[cols].std()
    return df

def get_processed_dataset() -> pd.DataFrame:
    df = get_base_dataset()
    df = remove_outliers(df)
    df.describe().transpose()[['mean', 'std', 'min', 'max']].to_csv('data_description.csv')
    df = z_score_all_but_target(df)
    return df


def split_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=["blueWins"])
    y: pd.Series = df["blueWins"]  # type: ignore
    return X, y

