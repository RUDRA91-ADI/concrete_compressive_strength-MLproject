
import pandas as pd

df = pd.read_excel("Concrete_Data.xls")

print(df.head())
print(df.shape)
print(df.columns)
print(df.info())
print(df.isnull().sum())
print(df.describe())
duplicate_row=df[df.duplicated(keep=False)]
print(duplicate_row)
print("total number of duplicated rows",len(duplicate_row))
print("unique duplicated rows",duplicate_row.drop_duplicates().shape[0])
duplicate_count=df.value_counts()
repeated_records = duplicate_count[duplicate_count>1]
print(repeated_records)
record_frequency = df.value_counts().reset_index(name="Occurrence_Count")
print(record_frequency)
unique_records = record_frequency[
    record_frequency["Occurrence_Count"] == 1
]

repeated_records = record_frequency[
    record_frequency["Occurrence_Count"] > 1
]
print(record_frequency["Occurrence_Count"].sum())

feature_columns = df.columns[:-1]

combination_frequency = (
    df.groupby(list(feature_columns), dropna=False)
      .size()
      .reset_index(name="Occurrence_Count")
)

repeated_combinations = combination_frequency[
    combination_frequency["Occurrence_Count"] > 1
]

unique_combinations = combination_frequency[
    combination_frequency["Occurrence_Count"] == 1
]
print("Repeated combinations:")
print(repeated_combinations.shape)

print("\nUnique combinations:")
print(unique_combinations.shape)

combination_summary = pd.DataFrame({
    "Category": ["Unique combinations", "Repeated combinations"],
    "Number_of_Combinations": [
        len(unique_combinations),
        len(repeated_combinations)
    ]
})

print(combination_summary)
print(
    repeated_combinations["Occurrence_Count"]
    .value_counts()
    .sort_index()
)

# Separate input features and target

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print(X.dtypes)
print("\nTarget data type:")
print(y.dtype)
print(X.dtypes)
print(X.describe().T)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training targets:", y_train.shape)
print("Testing targets:", y_test.shape)

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Training mean:", X_train_scaled.mean(axis=0))
print("Training std:", X_train_scaled.std(axis=0))
import pickle
with open("proccessed_data.pkl","wb")as file:
    object =(X_train_scaled, X_test_scaled, y_train, y_test)
    pickle.dump( object , file)
import os

print(os.path.getsize("proccessed_data.pkl"))