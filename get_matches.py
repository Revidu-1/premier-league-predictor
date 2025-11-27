import os
import time
import requests
import pandas as pd
from pathlib import Path
from io import BytesIO


API_KEY = os.getenv("FOOTBALL_DATA_API_KEY", "2bfa27f0582c46799ccdc9ae762f7876")  # fallback for demo
BASE_URL_API = "https://api.football-data.org/v4/competitions/PL/matches"
BASE_URL_CSV = "https://www.football-data.co.uk/mmz4281"
LEAGUE = "E0"  # Premier League
OUT_DIR = Path("data_combined")
OUT_DIR.mkdir(parents=True, exist_ok=True)

headers = {"X-Auth-Token": API_KEY}


def fetch_from_api(season: int) -> pd.DataFrame | None:
    print(f"[API] Fetching season {season} ...")
    r = requests.get(BASE_URL_API, headers=headers, params={"season": season}, timeout=30)
    if r.status_code == 403:
        print(f"  -> Restricted (plan). Skipping {season}.")
        return None
    if r.status_code != 200:
        print(f"  -> Error {season}: {r.status_code} {r.text}")
        return None

    data = r.json().get("matches", [])
    if not data:
        print(f"  -> No matches found for {season}.")
        return None

    df = pd.json_normalize(data)
    df["season_year"] = season
    print(f"  -> Got {len(df)} matches via API.")
    time.sleep(2)
    return df[[
        "season.startDate","season.endDate","utcDate","status",
        "homeTeam.name","awayTeam.name",
        "score.fullTime.home","score.fullTime.away","score.winner","season_year"
    ]].rename(columns={
        "season.startDate": "season_start",
        "season.endDate": "season_end",
        "utcDate": "date",
        "homeTeam.name": "home_team",
        "awayTeam.name": "away_team",
        "score.fullTime.home": "home_goals",
        "score.fullTime.away": "away_goals",
        "score.winner": "winner"
    })


def folder_for(season_start: int) -> str:
    # 2016 -> "1617", 2024 -> "2425"
    return f"{str(season_start)[-2:]}{str(season_start+1)[-2:]}"

def fetch_from_csv(season_start: int) -> pd.DataFrame | None:
    folder = folder_for(season_start)
    url = f"{BASE_URL_CSV}/{folder}/{LEAGUE}.csv"
    print(f"[CSV] Fetching {season_start}-{season_start+1}: {url}")

    r = requests.get(url, timeout=30)
    if r.status_code != 200 or len(r.content) < 200:
        print(f"  -> Not available (status {r.status_code}). Skipping.")
        return None

    df_raw = pd.read_csv(BytesIO(r.content), encoding="latin-1")
    need = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"}
    if not need.issubset(df_raw.columns):
        print(f"  -> Missing expected columns. Skipping {season_start}.")
        return None

    df_raw["Date"] = pd.to_datetime(df_raw["Date"], dayfirst=True, errors="coerce")
    df_raw = df_raw.dropna(subset=["Date"])

    winner_map = {"H": "HOME_TEAM", "A": "AWAY_TEAM", "D": "DRAW"}
    df_raw["winner"] = df_raw["FTR"].map(winner_map).fillna("DRAW")

    df = pd.DataFrame({
        "season_start": pd.NaT,
        "season_end": pd.NaT,
        "date": df_raw["Date"],
        "status": "FINISHED",
        "home_team": df_raw["HomeTeam"],
        "away_team": df_raw["AwayTeam"],
        "home_goals": df_raw["FTHG"].astype("Int64"),
        "away_goals": df_raw["FTAG"].astype("Int64"),
        "winner": df_raw["winner"],
        "season_year": season_start
    }).sort_values("date").reset_index(drop=True)

    print(f"  -> Got {len(df)} matches via CSV.")
    return df


def main():
    api_years = [2023, 2024]
    csv_years = list(range(2016, 2023))

    dfs = []

    # Fetch older seasons via CSV
    for y in csv_years:
        df = fetch_from_csv(y)
        if df is not None and not df.empty:
            dfs.append(df)

    # Fetch recent seasons via API
    for y in api_years:
        df = fetch_from_api(y)
        if df is not None and not df.empty:
            dfs.append(df)

    if not dfs:
        print("No data fetched.")
        return

    df_all = pd.concat(dfs, ignore_index=True)
    df_all = df_all.sort_values(["season_year", "date"])

    # Train: up to 2023 | Validation: 2024
    train_df = df_all[df_all["season_year"] < 2024]
    val_df = df_all[df_all["season_year"] == 2024]

    # Save
    train_path = OUT_DIR / "premier_league_train_2016_2023.csv"
    val_path = OUT_DIR / "premier_league_val_2024.csv"
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    print(f"\n✅ TRAIN: {len(train_df)} matches -> {train_path}")
    print(f"✅ VALIDATION: {len(val_df)} matches -> {val_path}")

if __name__ == "__main__":
    main()
