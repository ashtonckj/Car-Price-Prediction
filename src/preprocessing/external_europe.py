"""European listings (Part B step 3): data/external/european_used_cars_100k.csv -> data/processed/cars_europe.csv

New, unseen data for the saved models (src/external/evaluate_saved_models.py), in the same columns as cars_full.csv.
Source: KTHESAT, "European Used Cars 100k Sample", Hugging Face, CC BY-NC 4.0 (mobile.de / AutoScout24, prices in euros).

Prices are converted to MAD and get the same price rules as full.py; brand / model names, fuel, gearbox, mileage and
equipment are mapped to the Moroccan form. Missing Condition comes from training cars of the same age and mileage,
Fiscal Power from the horsepower (fiscal_power_from_hp); what is still missing is filled by the saved model. Only car models seen in training and prices inside the training price range are kept (training_reference).
See REPORT.md section 10.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.preprocessing import full
from src.shared import core_utils

RAW_CSV = ROOT_DIR / "data" / "external" / "european_used_cars_100k.csv"
OUT_PATH = ROOT_DIR / "data" / "processed" / "cars_europe.csv"
DOWNLOAD_URL = "https://huggingface.co/datasets/KTHESAT/european-used-cars-100k-sample"

# Euro -> dirham. One fixed (real) rate for every row. It does change R2 / MAPE and the rows inside the training price range,
# so it is not tuned to the scores (a higher rate made every model worse). 2026 average about 10.76-10.77 MAD per
# euro (wise.com / valutafx.com, range 10.59-10.94). Update the rate (and this comment) if you use another one.
MAD_PER_EUR = 10.77
ROUND_PRICE_TO = 10      # MAD
COLLECTION_YEAR = 2026   # snapshot of October 2026: later registration years are typing errors
TRAINING_YEAR = 2024     # cars_full.csv snapshot year: shift Year by -(COLLECTION_YEAR - TRAINING_YEAR) so car age matches

AGE_BANDS = [-1, 3, 7, 12, 20, 100]  # years, for the Condition fill
MILEAGE_BAND_QUANTILES = [0.2, 0.4, 0.6, 0.8]  # training mileage quintiles, for the Condition fill
MIN_SEEN = 10  # training cars a Brand + Model needs to count as seen (= OneHotEncoder min_frequency in core_utils)
PRICE_TOLERANCE = 0.5  # max log-price deviation from same Brand+Model+Fuel median after year-trend adjustment (~1.65x)

BAD_LISTING_RE = (
    r"motorschaden|getriebeschaden|bastler|defekt|schlacht|"
    r"accident[ée]|épave|epave|pour pi[eè]ces|non roulant|"
    r"incidentat[ao]|sinistrat[ao]|non marciante|guast[ao]|ricambi|"
    r"averiad[ao]|siniestr|despiece|"
    r"schadeauto|sloop|"
    r"salvage|spares|camper|wohnmobile|wohnmobil|bimobil|carado|kastenwagen|panzer|armoured|leasing|monatlich|cuota"
)

BRAND_NAMES = {"MINI": "Mini", "SEAT": "Seat", "CUPRA": "Cupra", "Andere": "Autres", "Sonstige": "Autres"}

# Moroccan equipment item -> words that mark it in the listing's equipment list (DE/FR/IT/ES/NL), lower case
EQUIPMENT = {
    "Electric Windows": ["fensterheber", "vitres électr", "vitres electr", "alzacristalli", "elevalunas", "elektrische ramen"],
    "CD/MP3/Bluetooth": ["bluetooth", "mp3", "cd"],
    "Alloy Wheels": ["leichtmetallfelgen", "alufelgen", "jantes", "cerchi in lega", "llantas de aleación", "lichtmetalen velgen"],
    "Air Conditioning": ["klima", "climatisation", "climatizzatore", "aire acondicionado", "climatizador", "airco"],
    "Airbags": ["airbag"],
    "Central Locking": ["zentralverriegelung", "verrouillage central", "chiusura centralizzata", "cierre centralizado", "centrale vergrendeling"],
    "Rear Camera": ["kamera", "camera", "caméra", "telecamera", "cámara"],
    "ABS": ["abs"],
    "Leather Seats": ["lederausstattung", "teilleder", "vollleder", "voll-leder", "leder", "cuir", "pelle", "cuero"],
    "Speed Limiter": ["geschwindigkeitsbegrenzer", "limiteur de vitesse", "limitatore di velocità", "limitador de velocidad", "snelheidsbegrenzer"],
    "Cruise Control": ["tempomat", "cruise control", "régulateur de vitesse", "regulateur de vitesse", "regolatore di velocità", "control de velocidad"],
    "Parking Sensors": ["einparkhilfe", "parksensor", "aide au stationnement", "aides au stationnement", "capteurs", "parcheggio", "aparcamiento", "parkeersensor"],
    "Onboard Computer": ["bordcomputer", "ordinateur de bord", "computer di bordo", "ordenador de a bordo", "boordcomputer"],
    "ESP": ["esp"],
    "Navigation System/GPS": ["navigationssystem", "navigation", "gps", "navigatore", "navegador", "navigatie"],
    "Sunroof": ["schiebedach", "panorama", "toit ouvrant", "toit panoram", "tetto apribile", "tetto panoram", "techo solar", "techo panorám", "schuifdak", "panoramadak"],
}

DOOR_BY_BODY_TYPE = {
    "Cabrio": 3, "Cabriolet": 3, "SportsCar": 3, "Coupé": 3, "SmallCar": 3,
    "Limousine": 5, "EstateCar": 5, "OffRoad": 5, "Van": 5, "Kombi": 5, "OtherCar": 5
}


def clean_model_name(brand, model):
    """Model name in the Moroccan form (full.clean_model first). Only the frequent cases where the two portals name the same
    car differently; an unknown model is still fine (the encoder treats it like a rare model)."""
    m = full.clean_model(brand, model)
    m = re.sub(r"\s*\(.*?\)", "", m).replace(" variant", "").strip()       # 'aygo (x)' -> 'aygo', 'passat variant' -> 'passat'
    if brand == "BMW":
        if re.fullmatch(r"[1-8]\d\d[a-z]*", m):                           # '320', '118i' -> 'serie 3', 'serie 1'
            return f"serie {m[0]}"
        if re.fullmatch(r"2\d\d\s+active tourer", m):
            return "serie 2"
    if brand == "Mercedes-Benz":
        found = re.fullmatch(r"(a|b|c|e|s|g|v|cla|cls|gla|glc|gle|gls|glk|ml|sl|slk)( klasse|\s?\d+.*)", m)
        if found:                                                        # 'c 220', 'c klasse' -> 'classe c'
            return f"classe {found.group(1)}"
    if brand == "Mini":
        if "countryman" in m:
            return "country man"
        if "clubman" in m:
            return "clubman"
        if "cabrio" in m:
            return "cabrio"
        if "cooper" in m:                                                # 'cooper s', 'john cooper works' -> 'cooper'
            return "cooper"
        if m.startswith("one"):                                          # 'one d', 'one clubman' -> 'one'
            return "one"
    if brand == "Kia" and m.startswith("cee'd"):
        return "ceed"
    if brand == "Volkswagen" and m == "tiguan allspace":
        return "tiguan"
    if brand == "Fiat":
        if m == "500c":
            return "500"
        if m == "500l cross":
            return "500l"
    if brand == "MG" and m in ("hs", "ehs"):
        return "mg hs" if m == "hs" else "hs phev"
    return m


def main_fuel(text):
    """'Hybrid (Benzin/Elektro), E10-geeignet' -> 'Hybrid'; 'Benzin' / 'Super 95' -> 'Petrol'; 'Strom' -> 'Electric'.
    AutoScout24 sometimes stores a one-letter code (b = petrol, d = diesel, e = electric, l = LPG)."""
    t = str(text).lower()
    if t in ("b", "d", "e", "l"):
        return {"b": "Petrol", "d": "Diesel", "e": "Electric", "l": "LPG"}[t]
    if "hybrid" in t or ("/" in t and re.search(r"elektr|electr", t)):   # 'Elektro/Benzin', 'Electro/Gasolina'
        return "Hybrid"
    if re.search(r"elektr|electr|el.ctrico|strom", t):
        return "Electric"
    if re.search(r"lpg|glp|autogas|cng|erdgas|aardgas", t):
        return "LPG"
    if "diesel" in t:
        return "Diesel"
    if re.search(r"benzin|super|gasolina", t):
        return "Petrol"
    return np.nan  # 'Andere', 'unknown', hydrogen, ethanol ...


def gearbox(text):
    t = str(text).lower()
    if "auto" in t:  # Automatik, Halbautomatik, Boîte automatique, Half/Semi-automaat
        return 1
    if "schalt" in t or "manu" in t:
        return 0
    return np.nan


def equipment_amount(text):
    """Number of the Moroccan data's 16 equipment items found in the listing's list or category dict; NaN if none is found."""
    try:
        obj = json.loads(text)
    except (TypeError, ValueError):
        return np.nan
    if isinstance(obj, dict):  # AutoScout24 stores {"Komfort": [...], "Sicherheit": [...], ...}
        items = [str(i).lower() for vals in obj.values() if isinstance(vals, list) for i in vals]
    elif isinstance(obj, list):
        items = [str(i).lower() for i in obj]
    else:
        return np.nan
    if not items:
        return np.nan
    found = sum(any(word in item for item in items for word in words) for words in EQUIPMENT.values())
    return found if found else np.nan


def training_reference():
    """From the training rows of cars_full.csv (same split and price range as core_utils.load_data_full, i.e. the rows the
    saved a2 / b1 models were trained on): those rows, the Brand + Model pairs with at least MIN_SEEN cars, and the log-price range."""
    from src.shared.core_utils import PRICE_QUANTILES, read_processed, split_rows
    cars = read_processed(full.OUT_PATH, full.main)
    X_train, y_train, *_ = split_rows(cars.drop(columns="Log Price"), cars[["Log Price"]])
    low, high = y_train["Log Price"].quantile(list(PRICE_QUANTILES))
    X_train = X_train[y_train["Log Price"].between(low, high)]
    counts = X_train.groupby(["Brand", "Model"]).size()
    return X_train, set(counts[counts >= MIN_SEEN].index), (low, high)


def fill_condition(df, train):
    """Missing Condition -> the most common training Condition of cars with the same age band and mileage band (an old,
    high-mileage car gets a lower condition than the overall most common one)."""
    edges = train["Mileage"].quantile(MILEAGE_BAND_QUANTILES).to_numpy()
    bands = lambda d: d.assign(**{"Age Band": pd.cut(TRAINING_YEAR - d["Year"], AGE_BANDS).astype(str),
                                  "Mileage Band": np.searchsorted(edges, d["Mileage"])})
    df = bands(df)
    core_utils.fill_from_train("Condition", [["Age Band", "Mileage Band"]], None, bands(train), df)
    return df.drop(columns=["Age Band", "Mileage Band"])


def fiscal_power_from_hp(df, train):
    """Moroccan CV is not in the listings. The car's horsepower rank inside its Brand + Model + Fuel (European cars) picks
    the training CV at the same rank: a 150 hp Golf diesel gets a higher CV than a 90 hp one. Falls back to Fuel rank
    when (Brand, Model, Fuel) is unseen in training."""
    keys = ["Brand", "Model", "Fuel"]
    rank = df.groupby(keys)["power_hp"].rank(pct=True).fillna(0.5)
    sorted_cv = {k: np.sort(v.to_numpy()) for k, v in train.dropna(subset=["Fiscal Power (CV)"]).groupby(keys)["Fiscal Power (CV)"]}
    rank_fuel = df.groupby("Fuel")["power_hp"].rank(pct=True).fillna(0.5)
    sorted_cv_fuel = {k: np.sort(v.to_numpy()) for k, v in train.dropna(subset=["Fiscal Power (CV)"]).groupby("Fuel")["Fiscal Power (CV)"]}

    def pick(key, fuel, r, rf, has_hp):
        cv = sorted_cv.get(key)
        if cv is not None:
            return cv[min(int(r * len(cv)), len(cv) - 1)]
        if has_hp:
            cv_f = sorted_cv_fuel.get(fuel)
            if cv_f is not None:
                return cv_f[min(int(rf * len(cv_f)), len(cv_f) - 1)]
        return np.nan

    return [
        pick(k, f, r, rf, hp)
        for k, f, r, rf, hp in zip(zip(*(df[c] for c in keys)), df["Fuel"], rank, rank_fuel, df["power_hp"].notna())
    ]


def drop_price_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Remove scam/down-payment/mislabelled price outliers compared to cars of the same Brand + Model + Fuel
    (falling back to Brand + Model for small groups) after removing the general age trend."""
    log_price = np.log1p(df["Price"])
    slope = np.polyfit(df["Year"], log_price, 1)[0]
    adjusted = log_price - slope * df["Year"]

    key_fuel = df["Brand"] + "|" + df["Model"] + "|" + df["Fuel"]
    key_model = df["Brand"] + "|" + df["Model"]
    fuel_median = adjusted.groupby(key_fuel).transform("median")
    fuel_count = adjusted.groupby(key_fuel).transform("count")
    model_median = adjusted.groupby(key_model).transform("median")
    model_count = adjusted.groupby(key_model).transform("count")

    typical = np.where(
        fuel_count >= full.MIN_GROUP_SIZE,
        fuel_median,
        np.where(model_count >= full.MIN_GROUP_SIZE, model_median, adjusted.median()),
    )
    return df[(adjusted - typical).abs() <= PRICE_TOLERANCE].copy()


def mileage_range(km) -> str:
    """89000 -> '85 000 - 89 999': km in this dataset's ranges (5k wide below 100k, 10k up to 200k, 50k up to 500k).
    Used for the external datasets, which give the mileage in km."""
    km = int(km)
    if km >= 500_000:
        return "Plus de 500 000"
    width = 5_000 if km < 100_000 else 10_000 if km < 200_000 else 50_000
    low = km // width * width
    return f"{low:,} - {low + width - 1:,}".replace(",", " ")


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    # The same car listed on both portals (mobile.de and AutoScout24): keep one, so it cannot be in both the calibration
    # and the scoring cars of evaluate_saved_models.py
    df = df.drop_duplicates(subset=["make", "model", "first_registration_year", "mileage_km", "price_eur"]).copy()

    # Price: euros -> MAD (rounded to 10 MAD), same price rules as full.py (placeholder test on the original euro value)
    df = df.dropna(subset=["price_eur"])
    df["Price"] = (df["price_eur"] * MAD_PER_EUR / ROUND_PRICE_TO).round().astype(int) * ROUND_PRICE_TO
    df = df[df["Price"].between(full.MIN_PRICE, full.MAX_PRICE)].copy()
    df = df[~df["price_eur"].round().astype(int).map(full.is_placeholder_price)]

    # Brand / Model / Year (align Year to the training snapshot so car age matches cars_full.csv)
    df = df.dropna(subset=["make", "model"])
    df = df[df["first_registration_year"] <= COLLECTION_YEAR]
    df["Brand"] = df["make"].map(full.clean_brand).replace(BRAND_NAMES)
    df["Model"] = [clean_model_name(b, m) for b, m in zip(df["Brand"], df["model"])]
    df["Year"] = df["first_registration_year"].astype(int) - (COLLECTION_YEAR - TRAINING_YEAR)

    # Drop salvage / accident-damaged / camper / leasing listings (but keep "unfallfrei" = accident-free)
    ver = df["version"].fillna("").str.lower()
    damaged = (
        (ver.str.contains("unfall", regex=False) & ~ver.str.contains("unfallfrei", regex=False))
        | ver.str.contains(BAD_LISTING_RE, regex=True)
    )
    df = df[~damaged].copy()

    # Columns of cars_full.csv
    df["Fuel"] = df["fuel_type"].map(main_fuel)
    df["Gearbox"] = df["transmission"].map(gearbox)
    df["Mileage Above 500000"] = (df["mileage_km"] >= 500_000).astype(int)
    df["Mileage"] = df["mileage_km"].map(mileage_range).map(full.mileage_midpoint)
    df["Equipment Amount"] = df["equipment"].map(equipment_amount)
    df["Fiscal Power Above 41"] = 0
    df["Condition"] = np.where((df["first_registration_year"] >= COLLECTION_YEAR - 1) & (df["mileage_km"] <= 100), 6, np.nan)
    df["Number of Doors"] = df["body_type"].map(DOOR_BY_BODY_TYPE)

    df = df.dropna(subset=["Fuel", "Gearbox"])
    df = drop_price_outliers(df)
    train, seen, (low, high) = training_reference()
    df = df[[pair in seen for pair in zip(df["Brand"], df["Model"])]].copy()  # only car models the saved models were trained on
    df["Log Price"] = np.log1p(df["Price"])
    df = df[df["Log Price"].between(low, high)].copy()  # only prices inside the training price range

    # Missing values learned from the training rows only (no European price is used)
    df = fill_condition(df, train)
    df["Fiscal Power (CV)"] = fiscal_power_from_hp(df, train)
    return df[full.FEATURE_COLUMNS + ["Log Price"]].drop_duplicates()


def main() -> None:
    if not RAW_CSV.exists():
        sys.exit(f"Download european_used_cars_100k.csv from {DOWNLOAD_URL} and save it as {RAW_CSV}")
    df = pd.read_csv(RAW_CSV, low_memory=False)
    df_clean = preprocess(df)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(OUT_PATH, index=False)

    print(f"[Europe preprocessing] Rows: {len(df):,} -> {len(df_clean):,} (car models seen in training, prices in the training price range)")
    print(f"Saved {OUT_PATH}")
    print(f"Price (MAD, 1 EUR = {MAD_PER_EUR} MAD): median {np.expm1(df_clean['Log Price']).median():,.0f}")
    print("Missing values (filled by the saved model's preprocessing, learned from cars_full.csv):")
    print(df_clean.isna().sum()[lambda s: s > 0].to_string() or "  none")


if __name__ == "__main__":
    main()
