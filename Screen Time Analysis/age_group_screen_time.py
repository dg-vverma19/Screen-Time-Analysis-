"""
Vivaan Verma
CSE 163 AC
This module creates a machine learning model to analyze the
dataset data.csv about screen time. This model predicts the specific
screen time interval for multiple age intervals, and the probability
of each screen time interval being present for each age interval.
"""

import pandas as pd
from mord import LogisticAT
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

file_name = 'data.csv'

# Convert to numerical for calculations
screen_time = {
    "Less than 2": 0,
    "2–4": 1,
    "4–6": 2,
    "6–8": 3,
    "8-10": 4,
    "More than 10": 5,
}
age_order = {
    "Below 18": 0,
    "18–24": 1,
    "25–34": 2,
    "35–44": 3,
    "45 and above": 4,
}

age_cols = [
    "Below 18",
    "18–24",
    "25–34",
    "35–44",
    "45 and above"
]

screen_time_cols = [
    "Less than 2",
    "2–4",
    "4–6",
    "6–8",
    "8-10",
    "More than 10"
]


def train_model(
        X_train: pd.Series, y_train: pd.Series) -> LogisticAT:
    """
    This function uses the X_train, and y_train, the parameters for
    the training data, both being panda Series, and creates and returns
    a LogisiticAT model fitted on these parameters.
    """
    model = LogisticAT(alpha=1.0)
    model.fit(X_train, y_train)
    return model


def test_model(
        X_test: pd.DataFrame,
        model: LogisticAT,
        y_test: pd.DataFrame) -> float:
    """
    This function uses X_test, model, and y_test, the machine learning
    model and the testing X and y variables, to predict the values of
    the machine learning model and return the mean_absolute error.
    """
    y_pred = model.predict(X_test)
    return mean_absolute_error(y_test, y_pred)


def evaluate_model(model: LogisticAT) -> tuple:
    """
    This function evaluates the provided LogisticAT model and returns
    a tuple of both the predictions, and the prediction probabilities.
    """
    ages = pd.DataFrame({"Age Group (ordinal)": [0, 1, 2, 3, 4]})

    predictions = model.predict(ages)
    probability = model.predict_proba(ages)

    trend = pd.Series(predictions, index=age_cols)
    likelyhood = pd.DataFrame(
        probability, index=age_cols, columns=screen_time_cols
    )

    return trend, likelyhood


def main():
    # Map the new data into the columns
    # These columns are in ordinal data, not just categorical
    df = pd.read_csv(file_name)
    df["Screen Time (ordinal)"] = df["Average Screen Time"].map(screen_time)
    df["Age Group (ordinal)"] = df["Age Group"].map(age_order)

    X = df[["Age Group (ordinal)"]]
    y = df["Screen Time (ordinal)"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = train_model(X_train, y_train)
    mae = test_model(X_test, model, y_test)
    trend, proba = evaluate_model(model)

    proba_percent = (proba * 100).round(1).astype(str) + "%"
    proba_percent
    proba_percent.to_html("probability_of_screen_time.html")

    print("Average predicted screen time by age group:")
    print(trend)
    print()
    print("Probability of each age group belonging in screen time")
    print(proba_percent)
    print()
    print("Mean Absolute Error of Model")
    print(mae)


if __name__ == "__main__":
    main()
