import pandas as pd

CURRENT_YEAR = 2026

def engineer_features(file_path):
    df = pd.read_csv(file_path)

    df["car_age"] = CURRENT_YEAR - df["year"]

    df["engine_volume_liters"] = df["volumecm3"] / 1000

    df["mileage_per_year"] = (
        df["mileagekilometers"] /
        df["car_age"].replace(0, 1)
    )

    df["is_newer_car"] = (df["year"] >= 2018).astype(int)

    df["is_high_mileage"] = (
        df["mileagekilometers"] >= 200000
    ).astype(int)

    df["brand_model"] = (
        df["make"] + "_" + df["model"]
    )

    return df


if __name__ == "__main__":
    featured = engineer_features("../data/cars_cleaned.csv")
    featured.to_csv("../data/cars_featured.csv", index=False)
    print("Feature engineering completed successfully.")