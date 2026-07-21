"""One-off script to fetch the UCI Default of Credit Card Clients dataset and save raw CSV."""
from ucimlrepo import fetch_ucirepo
import pandas as pd

ds = fetch_ucirepo(id=350)  # Default of Credit Card Clients

X = ds.data.features
y = ds.data.targets

df = pd.concat([X, y], axis=1)

COLUMN_MAP = {
    "X1": "LIMIT_BAL",
    "X2": "SEX",
    "X3": "EDUCATION",
    "X4": "MARRIAGE",
    "X5": "AGE",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
    "Y": "default_next_month",
}
df = df.rename(columns=COLUMN_MAP)

df.to_csv("data/raw/default_of_credit_card_clients.csv", index=False)

print("Shape:", df.shape)
print("Columns:", list(df.columns))
print(df.head())

with open("data/raw/variable_metadata.txt", "w", encoding="utf-8") as f:
    f.write(str(ds.variables.to_string()))
