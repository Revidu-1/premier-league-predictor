"""
Hyperparameter tuning using Optuna for LightGBM model
Install: pip install optuna
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import log_loss
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import optuna
from optuna.integration import LightGBMPruningCallback


def calculate_class_weights(y):
    """Calculate class weights to handle imbalanced classes."""
    counter = Counter(y)
    total = len(y)
    weights = {}
    for class_label, count in counter.items():
        weights[class_label] = total / (len(counter) * count)
    return weights


def prepare_data(train_features_path: str, val_features_path: str):
    """Load and prepare training data."""
    train_df = pd.read_csv(train_features_path)
    val_df = pd.read_csv(val_features_path)
    
    exclude_cols = ['date', 'home_team', 'away_team', 'season_year', 'winner', 'home_goals', 'away_goals']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df['winner']
    X_val = val_df[feature_cols].fillna(0)
    y_val = val_df['winner']
    
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_val_encoded = le.transform(y_val)
    
    class_weights = calculate_class_weights(y_train_encoded)
    
    return X_train, y_train_encoded, X_val, y_val_encoded, le, class_weights


def objective(trial, X_train, y_train, X_val, y_val, class_weights):
    """Optuna objective function for hyperparameter optimization."""
    
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': trial.suggest_int('num_leaves', 20, 100),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
        'feature_fraction': trial.suggest_float('feature_fraction', 0.7, 1.0),
        'bagging_fraction': trial.suggest_float('bagging_fraction', 0.7, 1.0),
        'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
        'max_depth': trial.suggest_int('max_depth', 5, 15),
        'min_data_in_leaf': trial.suggest_int('min_data_in_leaf', 5, 30),
        'lambda_l1': trial.suggest_float('lambda_l1', 0.01, 0.5, log=True),
        'lambda_l2': trial.suggest_float('lambda_l2', 0.01, 0.5, log=True),
        'min_gain_to_split': trial.suggest_float('min_gain_to_split', 0.0, 0.2),
        'verbose': -1,
        'force_row_wise': True,
        'class_weight': class_weights,
    }
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    model = lgb.train(
        params,
        train_data,
        valid_sets=[val_data],
        valid_names=['val'],
        num_boost_round=1000,
        callbacks=[
            LightGBMPruningCallback(trial, 'val', 'multi_logloss'),
            lgb.early_stopping(stopping_rounds=100, verbose=False),
        ]
    )
    
    y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
    logloss = log_loss(y_val, y_pred_proba)
    
    return logloss


def main():
    """Main hyperparameter tuning pipeline."""
    print("="*60)
    print("HYPERPARAMETER TUNING WITH OPTUNA")
    print("="*60)
    
    features_dir = Path("features")
    train_features_path = features_dir / "train_features.csv"
    val_features_path = features_dir / "val_features.csv"
    
    if not train_features_path.exists() or not val_features_path.exists():
        print("[ERROR] Feature files not found. Please run feature_engineering.py first.")
        return
    
    # Prepare data
    X_train, y_train, X_val, y_val, le, class_weights = prepare_data(
        train_features_path, val_features_path
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Features: {len(X_train.columns)}")
    
    # Create study
    study = optuna.create_study(
        direction='minimize',
        study_name='lightgbm_premier_league',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    )
    
    print("\nStarting hyperparameter optimization...")
    print("This may take 30-60 minutes depending on your system...")
    
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, X_val, y_val, class_weights),
        n_trials=50,  # Adjust based on time available
        timeout=3600,  # 1 hour timeout
        show_progress_bar=True
    )
    
    print("\n" + "="*60)
    print("OPTIMIZATION COMPLETE")
    print("="*60)
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best log loss: {study.best_value:.4f}")
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # Train final model with best parameters
    print("\n" + "="*60)
    print("TRAINING FINAL MODEL WITH BEST PARAMETERS")
    print("="*60)
    
    best_params = study.best_params.copy()
    best_params.update({
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'verbose': -1,
        'force_row_wise': True,
        'class_weight': class_weights,
    })
    
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    final_model = lgb.train(
        best_params,
        train_data,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        num_boost_round=2000,
        callbacks=[
            lgb.early_stopping(stopping_rounds=200, verbose=True),
            lgb.log_evaluation(period=200)
        ]
    )
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "lightgbm_model_tuned.txt"
    final_model.save_model(str(model_path))
    
    print(f"\n[OK] Tuned model saved to {model_path}")
    print(f"[OK] Best parameters saved above - update train_model.py with these values")


if __name__ == "__main__":
    try:
        import optuna
    except ImportError:
        print("[ERROR] Optuna not installed. Install with: pip install optuna")
        exit(1)
    
    main()



