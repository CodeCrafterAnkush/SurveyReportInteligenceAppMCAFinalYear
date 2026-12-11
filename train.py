import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


def main() -> None:
    df = pd.read_csv("survey_feedback_1000.csv")
    X = df["Feedback"].fillna("").astype(str)
    y = df["Expected_Sentiment"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    print(f"Validation Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds))

    joblib.dump({"vectorizer": vectorizer, "model": model}, "sentiment_model.joblib")
    print("Saved sentiment_model.joblib")


if __name__ == "__main__":
    main()