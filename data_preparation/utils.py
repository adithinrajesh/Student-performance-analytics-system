from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import pandas as pd


def one_hot_encoded_df(df: pd.DataFrame, categorical_columns: list) -> pd.DataFrame:
    one_hot_encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    preprocessor = ColumnTransformer(
        transformers=[
            ("onehot", one_hot_encoder, categorical_columns),
        ],
        remainder='passthrough'
    )
    df_encoded = preprocessor.fit_transform(df)
    feature_names = preprocessor.get_feature_names_out()
    df = pd.DataFrame(
        df_encoded,
        columns=feature_names,
        index=df.index
    )
    df.columns = (
        df.columns
        .str.replace("onehot__", "")
        .str.replace("remainder__", "")
    )
    return df
