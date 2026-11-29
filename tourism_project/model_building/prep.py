import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET_COL = "ProdTaken"


def prepare_data(data_path: str = DATA_PATH) -> None:
    df = pd.read_csv(data_path)
    print(f"Loaded dataset with shape: {df.shape}")

    # Drop unnecessary index/identifier columns
    cols_to_drop = [col for col in ["Unnamed: 0", "CustomerID"] if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
        print(f"Dropped columns: {cols_to_drop}")

    # Standardize known categorical typo ('Fe Male' -> 'Female')
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].replace("Fe Male", "Female")

    # Merge 'Unmarried' and 'Single' in MaritalStatus into 'Single'
    if "MaritalStatus" in df.columns:
        df["MaritalStatus"] = df["MaritalStatus"].replace("Unmarried", "Single")

    # Drop duplicate rows and rows with missing target
    df = df.drop_duplicates().dropna(subset=[TARGET_COL])

    # Impute any missing feature values safely
    for col in df.columns:
        if col == TARGET_COL:
            continue
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    Xtrain.to_csv("Xtrain.csv", index=False)
    Xtest.to_csv("Xtest.csv", index=False)
    ytrain.to_csv("ytrain.csv", index=False)
    ytest.to_csv("ytest.csv", index=False)

    print(f"Train shape: {Xtrain.shape}, Test shape: {Xtest.shape}")
    print("Saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")


if __name__ == "__main__":
    prepare_data()
