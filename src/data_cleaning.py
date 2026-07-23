import pandas as pd

def clean_data(file_path):
    df = pd.read_csv(file_path)

    # Standardizacija naziva kolona
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
    )

    # Uklanjanje duplikata
    df = df.drop_duplicates()

    # Validni podaci
    df = df[df["priceusd"] > 0]
    df = df[(df["year"] >= 1980) & (df["year"] <= 2025)]
    df = df[df["mileagekilometers"] >= 0]

    df.reset_index(drop=True, inplace=True)

    return df


if __name__ == "__main__":
    cleaned = clean_data("../data/cars.csv")
    cleaned.to_csv("../data/cars_cleaned.csv", index=False)
    print("Cleaning completed successfully.")