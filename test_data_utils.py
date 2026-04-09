import pandas as pd
import pytest
from data_utils import load_data, clean_missing, encode_smoker


@pytest.fixture
def sample_dataframe():
    dataframe = pd.DataFrame({
        "patient_id": ["PAT-000001", "PAT-000002", "PAT-000003", "PAT-000004"],
        "patient_name": ["James Smith", "Mary Johnson", "Robert Brown", "Linda Davis"],
        "age": [45, 60, 30, 55],
        "gender": ["Male", "Female", "Male", "Female"],
        "blood_pressure_systolic": [130.0, None, 120.0, 145.0],
        "cholesterol_level": [210.0, 250.0, None, 190.0],
        "bmi": [28.5, 32.0, 24.0, None],
        "smoking_status": ["Yes", "No", "No", "Yes"],
        "risk_level": ["Medium", "High", "Low", "High"]
    })
    return dataframe


def test_load_data():
    dataframe = load_data("data/patient_health_data.csv")

    assert isinstance(dataframe, pd.DataFrame)
    assert len(dataframe) == 12000
    assert "patient_id" in dataframe.columns


def test_clean_missing_no_nulls(sample_dataframe):
    cleaned_dataframe = clean_missing(sample_dataframe)

    assert cleaned_dataframe.isnull().sum().sum() == 0


def test_clean_missing_preserves_rows(sample_dataframe):
    cleaned_dataframe = clean_missing(sample_dataframe)

    assert len(cleaned_dataframe) == len(sample_dataframe)


def test_clean_missing_keeps_existing_values(sample_dataframe):
    cleaned_dataframe = clean_missing(sample_dataframe)

    assert cleaned_dataframe.loc[0, "blood_pressure_systolic"] == 130.0
    assert cleaned_dataframe.loc[0, "age"] == 45


def test_encode_smoker_values(sample_dataframe):
    encoded_dataframe = encode_smoker(sample_dataframe)

    assert encoded_dataframe["smoking_status"].tolist() == [1, 0, 0, 1]


def test_encode_smoker_preserves_rows(sample_dataframe):
    encoded_dataframe = encode_smoker(sample_dataframe)

    assert len(encoded_dataframe) == len(sample_dataframe)
