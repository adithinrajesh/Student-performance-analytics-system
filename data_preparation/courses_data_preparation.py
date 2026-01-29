import pandas as pd

from data_preparation.utils import one_hot_encoded_df


def courses_data_preparation(courses: pd.DataFrame) -> pd.DataFrame:
    categorical_cols = [
        "code_module"
    ]
    courses = one_hot_encoded_df(courses, categorical_cols)
    return courses


if __name__ == "__main__":
    courses = pd.read_csv("../data/raw_data/courses.csv")
    courses_preprocessed = courses_data_preparation(courses)
    courses_preprocessed.to_csv("../data/preprocessed_data/courses_preprocessed.csv", index=False)
