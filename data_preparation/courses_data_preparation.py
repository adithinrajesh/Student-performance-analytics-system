import pandas as pd


if __name__ == "__main__":
    courses = pd.read_csv("../data/raw_data/courses.csv")
    # From the data understanding, we know that courses is fine as is
    courses_preprocessed = courses
    courses_preprocessed.to_csv("../data/preprocessed_data/courses_preprocessed.csv", index=False)
