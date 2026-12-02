import pandas as pd
df = pd.read_excel("cneos_fireball_data.xlsx")

print(df.head())
print(df.shape)
print(df.columns)

print(df.isnull().sum())
df = df.drop_duplicates()

print(df.describe())
