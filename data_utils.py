import pandas as pd


def load_data(file_path):
    dataframe = pd.read_csv(file_path)
    return dataframe


def clean_missing(dataframe):
    cleaned_dataframe = dataframe.copy()
    numeric_columns = cleaned_dataframe.select_dtypes(include="number").columns

    for column in numeric_columns:
        median_value = cleaned_dataframe[column].median()
        cleaned_dataframe[column] = cleaned_dataframe[column].fillna(median_value)

    return cleaned_dataframe


def encode_smoker(dataframe):
    encoded_dataframe = dataframe.copy()
    encoded_dataframe["smoking_status"] = encoded_dataframe["smoking_status"].map({"Yes": 1, "No": 0})
    return encoded_dataframe
