import pandas as pd

COLUMNS = [
    "fDist", "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3Long", "fM3Trans", "fAlpha", "class",
]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, names=COLUMNS)
    df["class"] = (df["class"] == "g").astype(int)
    return df
