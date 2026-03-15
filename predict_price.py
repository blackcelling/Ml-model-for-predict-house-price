from pathlib import Path

import numpy as np
from joblib import load


def load_model(path: str):
    return load(path)


def predict_price(model, rooms: int, area: float) -> float:
    X = np.array([[rooms, area]], dtype=float)
    price = model.predict(X)[0]
    return float(price)


def main() -> None:
    base_dir = Path(__file__).parent
    model_path = base_dir / "models" / "house_price_model.joblib"

    if not model_path.exists():
        print("Модель не найдена. Сначала запустите `python train_model.py`.")
        return

    try:
        rooms = int(input("Введите количество комнат: "))
        area = float(input("Введите площадь (кв. метров): "))
    except ValueError:
        print("Ошибка ввода. Комнаты должны быть целым числом, площадь — числом.")
        return

    model = load_model(str(model_path))
    price = predict_price(model, rooms, area)
    print(f"Предсказанная цена: {price:.0f} у.е.")


if __name__ == "__main__":
    main()

