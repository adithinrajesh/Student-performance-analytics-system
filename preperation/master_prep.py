import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Load the CSV file
def load_csv(filename: str) -> pd.DataFrame:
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

# Display Information and Summary Stats
def displayInfo(df: pd.DataFrame):
    print("Original dataset shape:", df.shape)
    print(df.head())

    # Display basic information about the dataset
    print("\nData Information:")
    print(df.info())

    print("\nSummary Statistics:")
    print(df.describe())

    # Check for missing values
    print("\nMissing values before drop per column:")
    print(df.isnull().sum())

    df = df.dropna(subset=['score']) # Remove rows with missing scores

    print("\nMissing values after drop per column:")
    print(df.isnull().sum())


def _ensure_directory(path: str):
    # Create directory if it does not exist
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)

# Export the file as a CSV
def export_dataframe_to_csv(df: pd.DataFrame,
    filename: str,
    directory: str = "exports"
) -> str:
    # Validate input type
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame.")

    # Ensure correct file extension (.csv)
    if not filename.lower().endswith(".csv"):
        filename = f"{filename}.csv"

    # Build final path
    full_path = os.path.join(directory, filename)

    # Ensure export directory exists
    _ensure_directory(full_path)

    # Save CSV
    df.to_csv(full_path, index=False)

    return full_path

# Standardise a column
def standardise_column(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    mean = df[column_name].mean()
    std = df[column_name].std()

    if std == 0:
        raise ValueError(f"Standard deviation of column '{column_name}' is 0. Cannot standardise.")

    df[column_name] = (df[column_name] - mean) / std

    return df

# Normalise a column
def normalise_column(df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    col_min = df[column_name].min()
    col_max = df[column_name].max()

    if col_max == col_min:
        raise ValueError(f"Column '{column_name}' has constant value; cannot normalise.")

    df[column_name] = (df[column_name] - col_min) / (col_max - col_min)

    return df

# Split data into train and test
def split_train_test(df, test_size=0.2, random_state=42) -> pd.DataFrame:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True
    )

    return train_df, test_df