import pandas as pd
from data_preparation.utils import one_hot_encoded_df


# From the data understanding, we know that courses is fine as is and will only need one-hot encoding.
def courses_data_preparation(courses: pd.DataFrame) -> pd.DataFrame:
    categorical_cols = [
        "code_module",
        "code_presentation"
    ]
    courses = one_hot_encoded_df(courses, categorical_cols)
    return courses


if __name__ == "__main__":
    courses = pd.read_csv("../data/raw_data/courses.csv")
    courses_preprocessed = courses_data_preparation(courses)
    courses_preprocessed.to_csv("../data/preprocessed_data/courses_preprocessed.csv", index=False)
