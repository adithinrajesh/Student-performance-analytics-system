import pandas as pd
from data_preparation.utils import one_hot_encoded_df


def assessments_data_preparation(assessments: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    # get the module presentation length from courses to fill the missing dates of the final exams
    assessments = assessments.merge(
        courses[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left"
    )

    assessments["date"] = assessments["date"].fillna(
        assessments["module_presentation_length"]
    )

    assessments = assessments.drop(columns="module_presentation_length")

    if assessments_sanity_check(assessments):
        # One-hot encode categorical variables
        categorical_cols = [
            "code_module",
            "code_presentation",
            "assessment_type"
        ]
        assessments = one_hot_encoded_df(assessments, categorical_cols)
        return assessments
    else:
        raise ValueError("Assessments data failed sanity check after preparation.")


def assessments_sanity_check(assessments: pd.DataFrame) -> bool: # use before one-hot encoding
    # Ensure no missing values

    if assessments.isna().sum().sum() > 0:
        return False

    # Ensure that no assessment happens after the final exam
    exams = assessments[assessments["assessment_type"] == "Exam"]
    non_exams = assessments[assessments["assessment_type"] != "Exam"]

    latest_non_exam = non_exams.groupby(["code_module", "code_presentation"])["date"].max().reset_index()

    exam_check = exams.merge(
        latest_non_exam,
        on=["code_module", "code_presentation"],
        how="left"
    )

    violations = exam_check[exam_check["date_x"] < exam_check["date_y"]]

    return violations.empty


if __name__ == "__main__":
    assessments = pd.read_csv("../data/raw_data/assessments.csv")
    courses = pd.read_csv("../data/raw_data/courses.csv")
    assessments_preprocessed = assessments_data_preparation(assessments, courses)
    assessments_preprocessed.to_csv("../data/preprocessed_data/assessments_preprocessed.csv", index=False)
