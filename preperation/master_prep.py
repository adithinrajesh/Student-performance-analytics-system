import pandas as pd
import os

def load_csv(filename: str) -> pd.DataFrame:
    # EDIT THIS - depending on where we store the data
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(base_dir, "anonymisedData", filename)
    
    # Ensure data file exists
    if not os.path.exists(dataset_path):
        print(f"Error: {dataset_path} not found.")
        return

    try:
        # Load the dataset
        df = pd.read_csv(dataset_path, dtype=str)
    except Exception as e:
        raise ValueError(f"Failed to read CSV: {e}")

    return df

def displayInfo(df: pd.DataFrame):
    print("Original dataset shape:", df.shape)
    print(df.head())

    # Display basic information about the dataset
    print("\nData Information:")
    print(df.info())

    print("\nSummary Statistics:")
    print(df.describe())

    # Remove duplicate rows if applicable
    df = df.drop_duplicates()

    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())