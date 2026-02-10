import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_data(path):
    return pd.read_csv(path)


def preprocess_data(df):
    df = df.dropna()
    df = df[df['Price'] > 0]
    df['Car_Age'] = 2024 - df['Year']
    df.drop('Year', axis=1, inplace=True)
    return df


def build_model(X):
    categorical = X.select_dtypes(include='object').columns
    numerical = X.select_dtypes(exclude='object').columns

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical),
            ('num', 'passthrough', numerical)
        ]
    )

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', LinearRegression())
    ])

    return model


def evaluate_model(y_true, y_pred):
    print("MAE:", mean_absolute_error(y_true, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_true, y_pred)))
    print("R² Score:", r2_score(y_true, y_pred))


def main():
    df = load_data("data/car_data.csv")
    df = preprocess_data(df)

    X = df.drop('Price', axis=1)
    y = df['Price']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = build_model(X)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    evaluate_model(y_test, predictions)


if __name__ == "__main__":
    main()
