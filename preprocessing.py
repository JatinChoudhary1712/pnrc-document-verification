import pandas as pd
import json

df = pd.read_excel("data_500.xlsx", keep_default_na=True)

# Replace string representations of null with actual missing values
df = df.replace(["NULL", "null", "Null", ""], pd.NA)

# Drop any row containing a missing value
df = df.dropna()

with open("json_data", "w") as f:
    json.dump(df.to_dict(orient="index"), f, indent=4)