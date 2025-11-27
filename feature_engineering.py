"""
Feature Engineering for Premier League Match Prediction
Extracts features like team form, goals, head-to-head records, etc.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Tuple


def normalize_team_name(team: str) -> str:
    """Normalize team names from different data sources."""
    if pd.isna(team):
        return team
    
    team = str(team).strip()
    
    # Map variations to standard names (comprehensive mapping)
    name_mapping = {
        # Manchester United variations
        "Manchester United FC": "Man United",
        "Manchester United": "Man United",
        # Manchester City variations
        "Manchester City FC": "Man City",
        "Manchester City": "Man City",
        # Tottenham variations
        "Tottenham Hotspur FC": "Tottenham",
        "Tottenham Hotspur": "Tottenham",
        # Brighton variations
        "Brighton & Hove Albion FC": "Brighton",
        "Brighton & Hove Albion": "Brighton",
        # Wolves variations
        "Wolverhampton Wanderers FC": "Wolves",
        "Wolverhampton Wanderers": "Wolves",
        # Leicester variations
        "Leicester City FC": "Leicester",
        "Leicester City": "Leicester",
        # Bournemouth variations
        "AFC Bournemouth": "Bournemouth",
        # West Ham variations
        "West Ham United FC": "West Ham",
        "West Ham United": "West Ham",
        # Crystal Palace
        "Crystal Palace FC": "Crystal Palace",
        # Nottingham Forest
        "Nottingham Forest FC": "Nottingham Forest",
        # Newcastle variations
        "Newcastle United FC": "Newcastle",
        "Newcastle United": "Newcastle",
        # Ipswich
        "Ipswich Town FC": "Ipswich",
        # Southampton
        "Southampton FC": "Southampton",
        # Fulham
        "Fulham FC": "Fulham",
        # Chelsea
        "Chelsea FC": "Chelsea",
        # Arsenal
        "Arsenal FC": "Arsenal",
        # Liverpool
        "Liverpool FC": "Liverpool",
        # Everton
        "Everton FC": "Everton",
        # Aston Villa
        "Aston Villa FC": "Aston Villa",
        # Brentford
        "Brentford FC": "Brentford",
        # West Brom (if present)
        "West Brom": "West Brom",
        "West Bromwich Albion": "West Brom",
        # Stoke
        "Stoke": "Stoke",
        "Stoke City": "Stoke",
        # Sunderland
        "Sunderland": "Sunderland",
        # Swansea
        "Swansea": "Swansea",
        "Swansea City": "Swansea",
        # Watford
        "Watford": "Watford",
        # Hull
        "Hull": "Hull",
        "Hull City": "Hull",
        # Middlesbrough
        "Middlesbrough": "Middlesbrough",
        # Burnley
        "Burnley": "Burnley",
    }
    
    # Check exact match first
    if team in name_mapping:
        return name_mapping[team]
    
    # Try removing " FC" and check again
    team_no_fc = team.replace(" FC", "").strip()
    if team_no_fc in name_mapping:
        return name_mapping[team_no_fc]
    
    # If no mapping found, return cleaned version
    return team_no_fc if team_no_fc != team else team


def calculate_team_form(df: pd.DataFrame, team: str, date: pd.Timestamp, 
                        lookback_games: int = 5) -> Dict[str, float]:
    """
    Calculate team form statistics for the last N games before a given date.
    Returns: goals_for, goals_against, wins, draws, losses, points, goal_diff
    """
    # Get matches involving this team before the given date
    # Sort by date ascending, then take last N games (most recent)
    team_matches = df[
        ((df['home_team'] == team) | (df['away_team'] == team)) &
        (df['date'] < date) &
        (df['status'] == 'FINISHED')
    ].sort_values('date', ascending=True).tail(lookback_games)
    
    if len(team_matches) == 0:
        return {
            'goals_for': 0.0,
            'goals_against': 0.0,
            'wins': 0.0,
            'draws': 0.0,
            'losses': 0.0,
            'points': 0.0,
            'goal_diff': 0.0,
            'games_played': 0.0
        }
    
    goals_for = 0
    goals_against = 0
    wins = 0
    draws = 0
    losses = 0
    
    for _, match in team_matches.iterrows():
        if match['home_team'] == team:
            gf = match['home_goals']
            ga = match['away_goals']
        else:
            gf = match['away_goals']
            ga = match['home_goals']
        
        goals_for += gf if pd.notna(gf) else 0
        goals_against += ga if pd.notna(ga) else 0
        
        if match['winner'] == 'HOME_TEAM':
            result = 'win' if match['home_team'] == team else 'loss'
        elif match['winner'] == 'AWAY_TEAM':
            result = 'win' if match['away_team'] == team else 'loss'
        else:
            result = 'draw'
        
        if result == 'win':
            wins += 1
        elif result == 'draw':
            draws += 1
        else:
            losses += 1
    
    points = wins * 3 + draws
    goal_diff = goals_for - goals_against
    
    return {
        'goals_for': goals_for / len(team_matches),
        'goals_against': goals_against / len(team_matches),
        'wins': wins,
        'draws': draws,
        'losses': losses,
        'points': points,
        'goal_diff': goal_diff / len(team_matches),
        'games_played': len(team_matches)
    }


def calculate_head_to_head(df: pd.DataFrame, team1: str, team2: str, 
                          date: pd.Timestamp) -> Dict[str, float]:
    """Calculate head-to-head statistics between two teams."""
    h2h_matches = df[
        (((df['home_team'] == team1) & (df['away_team'] == team2)) |
         ((df['home_team'] == team2) & (df['away_team'] == team1))) &
        (df['date'] < date) &
        (df['status'] == 'FINISHED')
    ].sort_values('date')
    
    if len(h2h_matches) == 0:
        return {
            'h2h_team1_wins': 0.0,
            'h2h_team2_wins': 0.0,
            'h2h_draws': 0.0,
            'h2h_total_games': 0.0
        }
    
    team1_wins = 0
    team2_wins = 0
    draws = 0
    
    for _, match in h2h_matches.iterrows():
        if match['winner'] == 'HOME_TEAM':
            if match['home_team'] == team1:
                team1_wins += 1
            else:
                team2_wins += 1
        elif match['winner'] == 'AWAY_TEAM':
            if match['away_team'] == team1:
                team1_wins += 1
            else:
                team2_wins += 1
        else:
            draws += 1
    
    return {
        'h2h_team1_wins': team1_wins,
        'h2h_team2_wins': team2_wins,
        'h2h_draws': draws,
        'h2h_total_games': len(h2h_matches)
    }


def calculate_season_stats(df: pd.DataFrame, team: str, date: pd.Timestamp,
                          season_year: int) -> Dict[str, float]:
    """Calculate season statistics up to a given date."""
    season_matches = df[
        ((df['home_team'] == team) | (df['away_team'] == team)) &
        (df['season_year'] == season_year) &
        (df['date'] < date) &
        (df['status'] == 'FINISHED')
    ]
    
    if len(season_matches) == 0:
        return {
            'season_goals_for': 0.0,
            'season_goals_against': 0.0,
            'season_points': 0.0,
            'season_games': 0.0,
            'home_record_wins': 0.0,
            'home_record_draws': 0.0,
            'home_record_losses': 0.0,
            'away_record_wins': 0.0,
            'away_record_draws': 0.0,
            'away_record_losses': 0.0,
        }
    
    goals_for = 0
    goals_against = 0
    points = 0
    
    home_wins = 0
    home_draws = 0
    home_losses = 0
    away_wins = 0
    away_draws = 0
    away_losses = 0
    
    for _, match in season_matches.iterrows():
        is_home = match['home_team'] == team
        gf = match['home_goals'] if is_home else match['away_goals']
        ga = match['away_goals'] if is_home else match['home_goals']
        
        goals_for += gf if pd.notna(gf) else 0
        goals_against += ga if pd.notna(ga) else 0
        
        if match['winner'] == 'HOME_TEAM':
            if is_home:
                points += 3
                home_wins += 1
            else:
                away_losses += 1
        elif match['winner'] == 'AWAY_TEAM':
            if is_home:
                home_losses += 1
            else:
                points += 3
                away_wins += 1
        else:
            points += 1
            if is_home:
                home_draws += 1
            else:
                away_draws += 1
    
    return {
        'season_goals_for': goals_for / len(season_matches) if len(season_matches) > 0 else 0.0,
        'season_goals_against': goals_against / len(season_matches) if len(season_matches) > 0 else 0.0,
        'season_points': points,
        'season_games': len(season_matches),
        'home_record_wins': home_wins,
        'home_record_draws': home_draws,
        'home_record_losses': home_losses,
        'away_record_wins': away_wins,
        'away_record_draws': away_draws,
        'away_record_losses': away_losses,
    }


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create features for each match.
    This function should be applied chronologically to avoid data leakage.
    """
    print("Creating features...")
    df = df.copy()
    # Handle mixed date formats (ISO8601 with Z and simple format)
    # Convert to string, remove timezone Z, then parse
    date_str = df['date'].astype(str)
    date_str = date_str.str.replace('Z', '', regex=False)
    date_str = date_str.str.replace('T', ' ', regex=False)
    df['date'] = pd.to_datetime(date_str, errors='coerce')
    df['home_team'] = df['home_team'].apply(normalize_team_name)
    df['away_team'] = df['away_team'].apply(normalize_team_name)
    
    # Sort by date to ensure chronological processing
    df = df.sort_values('date').reset_index(drop=True)
    
    features = []
    
    for idx, match in df.iterrows():
        if idx % 100 == 0:
            print(f"  Processing match {idx+1}/{len(df)}")
        
        home_team = match['home_team']
        away_team = match['away_team']
        date = match['date']
        season_year = match['season_year']
        
        # Skip if essential data is missing
        if pd.isna(home_team) or pd.isna(away_team) or pd.isna(date):
            continue
        
        # Home team features
        home_form = calculate_team_form(df, home_team, date, lookback_games=5)
        home_season = calculate_season_stats(df, home_team, date, season_year)
        
        # Away team features
        away_form = calculate_team_form(df, away_team, date, lookback_games=5)
        away_season = calculate_season_stats(df, away_team, date, season_year)
        
        # Head-to-head features
        h2h = calculate_head_to_head(df, home_team, away_team, date)
        
        # Create feature row
        feature_row = {
            'date': date,
            'home_team': home_team,
            'away_team': away_team,
            'season_year': season_year,
            # Home team form (last 5 games)
            'home_form_goals_for': home_form['goals_for'],
            'home_form_goals_against': home_form['goals_against'],
            'home_form_points': home_form['points'],
            'home_form_goal_diff': home_form['goal_diff'],
            'home_form_wins': home_form['wins'],
            # Away team form (last 5 games)
            'away_form_goals_for': away_form['goals_for'],
            'away_form_goals_against': away_form['goals_against'],
            'away_form_points': away_form['points'],
            'away_form_goal_diff': away_form['goal_diff'],
            'away_form_wins': away_form['wins'],
            # Home team season stats
            'home_season_goals_for': home_season['season_goals_for'],
            'home_season_goals_against': home_season['season_goals_against'],
            'home_season_points': home_season['season_points'],
            'home_season_games': home_season['season_games'],
            'home_home_wins': home_season['home_record_wins'],
            # Away team season stats
            'away_season_goals_for': away_season['season_goals_for'],
            'away_season_goals_against': away_season['season_goals_against'],
            'away_season_points': away_season['season_points'],
            'away_season_games': away_season['season_games'],
            'away_away_wins': away_season['away_record_wins'],
            # Head-to-head
            'h2h_home_wins': h2h['h2h_team1_wins'],
            'h2h_away_wins': h2h['h2h_team2_wins'],
            'h2h_draws': h2h['h2h_draws'],
            'h2h_total': h2h['h2h_total_games'],
            # Target variable
            'winner': match.get('winner', None),
            'home_goals': match.get('home_goals', None),
            'away_goals': match.get('away_goals', None),
        }
        
        features.append(feature_row)
    
    features_df = pd.DataFrame(features)
    
    # Add derived features
    features_df['form_diff'] = features_df['home_form_points'] - features_df['away_form_points']
    features_df['goals_for_diff'] = features_df['home_season_goals_for'] - features_df['away_season_goals_for']
    features_df['goals_against_diff'] = features_df['away_season_goals_against'] - features_df['home_season_goals_against']
    features_df['points_diff'] = features_df['home_season_points'] - features_df['away_season_points']
    
    print(f"[OK] Created {len(features_df)} feature rows")
    return features_df


def main():
    """Process training and validation data."""
    data_dir = Path("data_combined")
    train_path = data_dir / "premier_league_train_2016_2023.csv"
    val_path = data_dir / "premier_league_val_2024.csv"
    
    print("Loading data...")
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    
    # Combine for feature engineering (we'll split later)
    all_df = pd.concat([train_df, val_df], ignore_index=True)
    
    print("Creating features for all matches...")
    features_df = create_features(all_df)
    
    # Split back into train and validation
    train_features = features_df[features_df['season_year'] < 2024].copy()
    val_features = features_df[features_df['season_year'] == 2024].copy()
    
    # Save features
    output_dir = Path("features")
    output_dir.mkdir(exist_ok=True)
    
    train_features_path = output_dir / "train_features.csv"
    val_features_path = output_dir / "val_features.csv"
    
    train_features.to_csv(train_features_path, index=False)
    val_features.to_csv(val_features_path, index=False)
    
    print(f"\n[OK] TRAIN FEATURES: {len(train_features)} matches -> {train_features_path}")
    print(f"[OK] VAL FEATURES: {len(val_features)} matches -> {val_features_path}")
    print(f"\nFeature columns: {len(train_features.columns)}")
    print(f"Columns: {list(train_features.columns)}")


if __name__ == "__main__":
    main()

