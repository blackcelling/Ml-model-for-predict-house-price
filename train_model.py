import pandas as pd
from sklearn.linear_model import LinearRegression
from joblib import dump
from pathlib import Path


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def train_regression_model(df: pd.DataFrame):
    # Features: number of rooms and area (square meters)
    X = df[["rooms", "area"]]
    # Target: price
    y = df["price"]

    model = LinearRegression()
    model.fit(X, y)
    return model


def save_model(model, path: str) -> None:
    dump(model, path)


def main() -> None:
    base_dir = Path(__file__).parent
    data_path = base_dir / "data" / "houses.csv"
    model_path = base_dir / "models" / "house_price_model.joblib"

    # Create models directory if it does not exist
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_data(str(data_path))
    model = train_regression_model(df)
    save_model(model, str(model_path))

    print(f"Модель обучена и сохранена в: {model_path}")


if __name__ == "__main__":
    main()

