import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
from data_utils import load_data, clean_missing, encode_smoker


def preprocess_data(dataframe):
    cleaned_dataframe = clean_missing(dataframe)
    cleaned_dataframe = encode_smoker(cleaned_dataframe)
    cleaned_dataframe = cleaned_dataframe.drop(columns=["patient_id", "patient_name"])
    cleaned_dataframe = pd.get_dummies(cleaned_dataframe, columns=["gender", "exercise_frequency", "family_history"], dtype=int)
    return cleaned_dataframe


def train_model(features, target):
    model = RandomForestClassifier(n_estimators=50, max_depth=10, random_state=42)
    model.fit(features, target)
    return model


def save_model(model, file_path):
    joblib.dump(model, file_path)
    return file_path


if __name__ == "__main__":
    training_dataframe = load_data("data/patient_health_data.csv")

    cleaned_dataframe = preprocess_data(training_dataframe)

    cleaned_dataframe.to_csv("data/cleaned_patient_data.csv", index=False)

    label_encoder = LabelEncoder()
    cleaned_dataframe["risk_level"] = label_encoder.fit_transform(cleaned_dataframe["risk_level"])

    features = cleaned_dataframe.drop(columns=["risk_level"])
    target = cleaned_dataframe["risk_level"]

    features_train, features_test, target_train, target_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    model = train_model(features_train, target_train)

    predictions_test = model.predict(features_test)
    accuracy = accuracy_score(target_test, predictions_test)
    report = classification_report(target_test, predictions_test, target_names=label_encoder.classes_)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Classification Report:\n{report}")

    saved_path = save_model(model, "trained_model.pkl")
    print(f"Model saved to: {saved_path}")

    prediction_dataframe = load_data("data/patient_prediction_data.csv")
    original_prediction_dataframe = prediction_dataframe.copy()

    cleaned_prediction_dataframe = preprocess_data(prediction_dataframe)

    training_columns = features.columns
    cleaned_prediction_dataframe = cleaned_prediction_dataframe.reindex(columns=training_columns, fill_value=0)

    predicted_labels = model.predict(cleaned_prediction_dataframe)
    predicted_risk_level = label_encoder.inverse_transform(predicted_labels)

    original_prediction_dataframe["predicted_risk_level"] = predicted_risk_level
    original_prediction_dataframe.to_csv("predicted_patients.csv", index=False)

    print(f"Predictions saved to: predicted_patients.csv")
    print(f"Sample predictions:")
    print(original_prediction_dataframe[["patient_id", "patient_name", "age", "smoking_status", "predicted_risk_level"]].head(10).to_string(index=False))
