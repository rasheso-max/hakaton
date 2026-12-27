"""טעינת נתונים, אימון והערכת מודל לחיזוי מספרי. אין כאן הגדרות של נושא מסוים."""

import csv
from math import isfinite
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


def load_data(path: Path, features: list[str], target: str) -> pd.DataFrame:
    """קריאת השדות שנבחרו בשמותיהם, ללא תלות בסדר העמודות בקובץ."""
    if not isinstance(features, list) or len(features) not in (3, 4):
        raise ValueError("הגדירו ב־FEATURES רשימה של שלושה או ארבעה שדות.")
    fields = features + [target]
    if not all(isinstance(name, str) and name.strip() for name in fields):
        raise ValueError("לכל קלט וליעד חייב להיות שם עמודה.")
    if len(set(fields)) != len(fields):
        raise ValueError("שמות הקלטים והיעד חייבים להיות שונים זה מזה.")

    # קובץ שנשמר בגיליון אלקטרוני עשוי לכלול סימן BOM בתחילתו.
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        if not header or not all(name.strip() for name in header):
            raise ValueError("חסרה שורת כותרות תקינה בקובץ הנתונים.")
        if len(set(header)) != len(header):
            raise ValueError("נמצאו שמות עמודות כפולים בקובץ הנתונים.")
        missing = [name for name in fields if name not in header]
        if missing:
            raise ValueError("עמודות חסרות בקובץ הנתונים: " + ", ".join(missing))
        indices = [header.index(name) for name in fields]
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(f"מספר שדות שגוי בשורה {reader.line_num}.")
            rows.append([row[i] for i in indices])

    data = pd.DataFrame(rows, columns=fields)
    for name in fields:
        data[name] = pd.to_numeric(data[name], errors="coerce")
        if not data[name].map(isfinite).all():
            raise ValueError(f"בעמודה {name} חסר ערך או שנמצא ערך שאינו מספר סופי.")
    return data


def train_model(data: pd.DataFrame, features: list[str], target: str):
    """אימון חד־פעמי לשני התרחישים. שתי השגיאות נמדדות על אותן שורות בדיקה."""
    if len(data) < 2:
        raise ValueError("דרושות לפחות שתי רשומות כדי להפריד אימון ובדיקה.")
    # חלוקה אקראית מתאימה לתצפיות עצמאיות. בנתונים תלויי זמן התאימו את החלוקה.
    x_train, x_test, y_train, y_test = train_test_split(
        data[features], data[target], test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    baseline = DummyRegressor(strategy="mean")
    model.fit(x_train, y_train)
    baseline.fit(x_train, y_train)
    model_mae = mean_absolute_error(y_test, model.predict(x_test))
    baseline_mae = mean_absolute_error(y_test, baseline.predict(x_test))
    return model, model_mae, baseline_mae


def predict(model: RandomForestRegressor, scenario: dict[str, float]) -> float:
    """חיזוי לפי שמות השדות שעליהם המודל אומן, גם אם סדר המפתחות שונה."""
    names = list(model.feature_names_in_)
    if not isinstance(scenario, dict) or set(scenario) != set(names):
        raise ValueError("שדות התרחיש צריכים להתאים בדיוק לרשימת FEATURES.")
    for name, value in scenario.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"בתרחיש נדרש מספר סופי עבור {name}.")
    inputs = pd.DataFrame([scenario], columns=names)
    return float(model.predict(inputs)[0])
