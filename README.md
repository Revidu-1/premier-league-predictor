# Premier League Match Predictor

A machine learning project that predicts Premier League match outcomes (Home Win, Draw, Away Win) using historical match data and team statistics.

## Overview

This project uses LightGBM to predict Premier League match results based on:
- Team form (last 5 games)
- Season statistics (goals, points, wins)
- Head-to-head records
- Home/away performance

The model achieves **51.05% accuracy** on validation data (2024 season), which is significantly better than random guessing (33.3% for 3-class classification).

## Features

- **Data Collection**: Fetches Premier League match data from multiple sources (API and CSV)
- **Feature Engineering**: Creates comprehensive features including:
  - Team form metrics (goals for/against, points, wins from last 5 games)
  - Season statistics (cumulative goals, points, home/away records)
  - Head-to-head historical records
  - Derived features (form differences, goal differences)
- **Machine Learning**: LightGBM gradient boosting model with optimized hyperparameters
- **Model Evaluation**: Comprehensive metrics including accuracy, classification report, and confusion matrix

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone this repository:
```bash
git clone https://github.com/Revidu-1/premier-league-predictor.git
cd premier-league-predictor
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. (Optional) Set up API key for Football Data API:
   - Get a free API key from [football-data.org](https://www.football-data.org/)
   - Set environment variable: `FOOTBALL_DATA_API_KEY=your_key_here`
   - Or the script will use a demo key (may have rate limits)

## Usage

### Step 1: Collect Data

Fetch Premier League match data:
```bash
python get_matches.py
```

This will:
- Download historical data from 2016-2023 (CSV source)
- Fetch recent data from 2023-2024 (API)
- Save training data (2016-2023) and validation data (2024) to `data_combined/`

### Step 2: Generate Features

Create features from raw match data:
```bash
python feature_engineering.py
```

This will:
- Process all matches chronologically
- Calculate team form, season stats, and head-to-head records
- Save features to `features/train_features.csv` and `features/val_features.csv`

### Step 3: Train Model

Train the LightGBM model:
```bash
python train_model.py
```

This will:
- Train the model on 2016-2023 data
- Evaluate on 2024 validation data
- Save the trained model to `models/lightgbm_model.txt`
- Save label encoder to `models/label_encoder.pkl`
- Generate validation predictions to `models/predictions_val.csv`

## Project Structure

```
premier-league-predictor/
├── get_matches.py              # Data collection script
├── feature_engineering.py      # Feature creation pipeline
├── train_model.py              # Model training and evaluation
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── data_combined/              # Raw match data
│   ├── premier_league_train_2016_2023.csv
│   └── premier_league_val_2024.csv
│
├── features/                   # Engineered features
│   ├── train_features.csv
│   └── val_features.csv
│
└── models/                     # Trained models and outputs
    ├── lightgbm_model.txt      # Trained LightGBM model
    ├── label_encoder.pkl        # Label encoder for predictions
    └── predictions_val.csv      # Validation set predictions
```

## Model Performance

### Validation Results (2024 Season)

- **Accuracy**: 51.05%
- **Best Performance**: Predicting HOME_TEAM wins (85% recall)
- **Classes**: HOME_TEAM, DRAW, AWAY_TEAM

### Top 10 Most Important Features

1. Goals for difference (season)
2. Points difference (season)
3. Goals against difference (season)
4. Home team season goals for
5. Away team season goals against
6. Away team season goals for
7. Home team season goals against
8. Home team season points
9. Away form goal difference
10. Form points difference

## Features Explained

The model uses 28 features:

**Team Form (Last 5 Games)**
- Goals for/against (average)
- Points earned
- Goal difference
- Wins count

**Season Statistics**
- Goals for/against (average per game)
- Total points
- Games played
- Home/away win records

**Head-to-Head**
- Historical wins for each team
- Draws count
- Total matches played

**Derived Features**
- Form difference (home vs away)
- Goals for difference
- Goals against difference
- Points difference

## Dependencies

- `pandas>=2.0.0` - Data manipulation
- `numpy>=1.24.0` - Numerical operations
- `lightgbm>=4.0.0` - Gradient boosting model
- `scikit-learn>=1.3.0` - Machine learning utilities
- `requests>=2.31.0` - API data fetching

## Future Improvements

- [ ] Create prediction script for new/future matches
- [ ] Add web interface or API for predictions
- [ ] Implement model retraining pipeline
- [ ] Add more features (injuries, weather, referee stats)
- [ ] Hyperparameter tuning with Optuna/Bayesian optimization
- [ ] Ensemble methods (combine multiple models)
- [ ] Real-time prediction updates

## Notes

- The model processes matches chronologically to avoid data leakage
- Team names are normalized to handle variations (e.g., "Manchester United FC" → "Man United")
- Early matches in a season may have limited historical data (handled with defaults)
- The model is trained on data up to 2023 and validated on 2024 data

## License

This project is for educational purposes.

## Author

Premier League Match Predictor - Machine Learning Project

