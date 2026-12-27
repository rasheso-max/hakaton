"""נקודת הכניסה של הקבוצה. הריצו python main.py או python main.py --check."""

import argparse
import csv
import sys
from math import isfinite
from pathlib import Path

try:
    from model import load_data, predict, train_model
except ModuleNotFoundError as error:
    raise SystemExit(
        f"חסרה ספרייה ({error.name}). הריצו בסביבת הפרויקט את הפקודה\n"
        "python -m pip install -r requirements.txt"
    ) from None


def check_installation():
    """בדיקה טכנית בזיכרון בלבד. אינה קוראת או כותבת את קובץ הנתונים של הקבוצה."""
    import pandas as pd
    from sklearn.datasets import make_regression

    x, y = make_regression(n_samples=30, n_features=3, random_state=42)
    fields = ["x1", "x2", "x3"]
    data = pd.DataFrame(x, columns=fields)
    data["y"] = y
    model, mae, baseline_mae = train_model(data, fields, "y")
    result = predict(model, dict.fromkeys(fields, 0.0))
    if not all(isfinite(v) for v in (result, mae, baseline_mae)):
        raise ValueError("בדיקת ההתקנה החזירה ערך לא תקין.")
    print("OK | הספריות, האימון והחיזוי פועלים. קובץ הנתונים של הקבוצה לא נבדק.")


def run_project():
    import config as cfg

    path = Path(__file__).resolve().parent / cfg.DATA_FILE
    data = load_data(path, cfg.FEATURES, cfg.TARGET)
    if data.empty:
        print(f"הקובץ {path.name} מכיל כותרות בלבד. עדיין אין נתונים לאימון.")
        print("1. הגדירו ב־config.py את הקלטים, היעד ויחידת המידה.")
        print("2. התאימו את כותרות הקובץ והוסיפו רשומות עם תוצאה ידועה.")
        print("3. מלאו את שני התרחישים ב־config.py והריצו שוב.")
        return

    model, mae, baseline_mae = train_model(data, cfg.FEATURES, cfg.TARGET)
    print(f"{cfg.TOPIC} | {len(data)} רשומות | {cfg.TARGET}")
    print(f"MAE (model)    = {mae:.3f} {cfg.UNIT}")
    print(f"MAE (baseline) = {baseline_mae:.3f} {cfg.UNIT}")

    # TODO לקבוצה: קבלו את הקלטים בממשק ובדקו את כללי התחום לפני החיזוי.
    # אפשר להפעיל את predict שוב עם קלט חדש בלי לאמן מחדש.
    a = predict(model, cfg.SCENARIO_A)
    b = predict(model, cfg.SCENARIO_B)
    print(f"A = {a:.3f} {cfg.UNIT}")
    print(f"B = {b:.3f} {cfg.UNIT}")
    print(f"B - A = {b - a:+.3f} {cfg.UNIT}")
    # TODO לקבוצה: הוסיפו מדד תוצאה שני, הציגו השוואה והסבירו את ההחלטה.


def main():
    parser = argparse.ArgumentParser(description="הפעלת שלד החיזוי המקומי")
    parser.add_argument("--check", action="store_true", help="בדיקת התקנה ללא נתוני הקבוצה")
    args = parser.parse_args()
    try:
        if args.check:
            check_installation()
        else:
            run_project()
    except FileNotFoundError as error:
        print(f"הקובץ {error.filename} לא נמצא. בדקו את DATA_FILE בקובץ config.py.", file=sys.stderr)
        return 1
    except UnicodeDecodeError:
        print("שמרו את קובץ הנתונים בקידוד UTF-8.", file=sys.stderr)
        return 1
    except (ValueError, OSError, csv.Error, SyntaxError, AttributeError, NameError, TypeError) as error:
        print(f"שגיאה בהגדרות או בנתונים — {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
