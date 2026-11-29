import os
import pandas as pd

DATA_PATH = "tourism_project/data/tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID",
    "ProdTaken",
    "Age",
    "TypeofContact",
    "CityTier",
    "DurationOfPitch",
    "Occupation",
    "Gender",
    "NumberOfPersonVisiting",
    "NumberOfFollowups",
    "ProductPitched",
    "PreferredPropertyStar",
    "MaritalStatus",
    "NumberOfTrips",
    "Passport",
    "PitchSatisfactionScore",
    "OwnCar",
    "NumberOfChildrenVisiting",
    "Designation",
    "MonthlyIncome",
]


def register_dataset(path: str = DATA_PATH) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    print(f"Dataset loaded successfully from: {path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print("Missing values per column:")
    print(df.isnull().sum()[df.isnull().sum() > 0])
    print("\nTarget (ProdTaken) distribution:")
    print(df["ProdTaken"].value_counts().to_dict())


if __name__ == "__main__":
    register_dataset()
