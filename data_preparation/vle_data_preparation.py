import pandas as pd
from data_preparation.utils import one_hot_encoded_df


def vle_data_preparation(vle: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    vle["week_from"] = vle["week_from"] * 7
    vle["week_to"] = vle["week_to"] * 7 + 6
    vle = vle.rename(columns={"week_from": "day_from", "week_to": "day_to"})
    vle["always_available"] = (vle["day_from"].isna() & vle["day_to"].isna()).astype(int)
    vle["day_from"] = vle["day_from"].fillna(0)
    vle = vle.merge(
        courses[["code_module", "code_presentation", "module_presentation_length"]],
        on=["code_module", "code_presentation"],
        how="left"
    )
    vle["day_to"] = vle["day_to"].fillna(vle["module_presentation_length"])
    vle = vle.drop(columns="module_presentation_length")
    categorical_cols = [
        "code_module",
        "code_presentation",
        "activity_type"
    ]
    vle = one_hot_encoded_df(vle, categorical_cols)
    return vle


if __name__ == "__main__":
    vle = pd.read_csv("../data/raw_data/vle.csv")
    courses = pd.read_csv("../data/raw_data/courses.csv")
    vle_preprocessed = vle_data_preparation(vle, courses)
    vle_preprocessed.to_csv("../data/preprocessed_data/vle_preprocessed.csv", index=False)
