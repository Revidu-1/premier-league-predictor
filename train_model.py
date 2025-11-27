"""
Train LightGBM model for Premier League match prediction
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import pickle


def prepare_data(train_features_path: str, val_features_path: str):
    """Load and prepare training data."""
    print("Loading features...")
    train_df = pd.read_csv(train_features_path)
    val_df = pd.read_csv(val_features_path)
    
    # Feature columns (exclude target and metadata)
    exclude_cols = ['date', 'home_team', 'away_team', 'season_year', 'winner', 'home_goals', 'away_goals']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    # Prepare training data
    X_train = train_df[feature_cols].fillna(0)
    y_train = train_df['winner']
    
    # Prepare validation data
    X_val = val_df[feature_cols].fillna(0)
    y_val = val_df['winner']
    
    # Encode labels
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_val_encoded = le.transform(y_val)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Features: {len(feature_cols)}")
    print(f"Feature columns: {feature_cols}")
    
    return X_train, y_train_encoded, X_val, y_val_encoded, y_train, y_val, feature_cols, le


def train_lightgbm(X_train, y_train, X_val, y_val, feature_cols):
    """Train LightGBM model with hyperparameters tuned for football prediction."""
    
    # LightGBM parameters optimized for multi-class classification
    params = {
        'objective': 'multiclass',
        'num_class': 3,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': 0,
        'max_depth': 7,
        'min_data_in_leaf': 20,
        'lambda_l1': 0.1,
        'lambda_l2': 0.1,
    }
    
    # Create datasets
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    print("\nTraining LightGBM model...")
    print(f"Parameters: {params}")
    
    # Train model
    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        num_boost_round=500,
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=50)
        ]
    )
    
    return model


def evaluate_model(model, X_val, y_val, y_val_original, label_encoder):
    """Evaluate model performance."""
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    # Predictions
    y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    # Accuracy
    accuracy = accuracy_score(y_val, y_pred)
    print(f"\nAccuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_val_original, y_pred_labels, 
                                target_names=label_encoder.classes_))
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_val_original, y_pred_labels, labels=label_encoder.classes_)
    cm_df = pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_)
    print(cm_df)
    
    # Feature importance
    print("\n" + "="*50)
    print("TOP 20 MOST IMPORTANT FEATURES")
    print("="*50)
    feature_importance = pd.DataFrame({
        'feature': X_val.columns,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    
    print(feature_importance.head(20).to_string(index=False))
    
    return y_pred_labels, y_pred_proba


def main():
    """Main training pipeline."""
    features_dir = Path("features")
    train_features_path = features_dir / "train_features.csv"
    val_features_path = features_dir / "val_features.csv"
    
    # Check if features exist
    if not train_features_path.exists() or not val_features_path.exists():
        print(" Feature files not found. Please run feature_engineering.py first.")
        return
    
    # Prepare data
    X_train, y_train, X_val, y_val, y_train_orig, y_val_orig, feature_cols, le = prepare_data(
        train_features_path, val_features_path
    )
    
    # Train model
    model = train_lightgbm(X_train, y_train, X_val, y_val, feature_cols)
    
    # Evaluate
    y_pred, y_pred_proba = evaluate_model(model, X_val, y_val, y_val_orig, le)
    
    # Save model
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "lightgbm_model.txt"
    encoder_path = models_dir / "label_encoder.pkl"
    
    model.save_model(str(model_path))
    with open(encoder_path, 'wb') as f:
        pickle.dump(le, f)
    
    print(f" Model saved to {model_path}")
    print(f" Label encoder saved to {encoder_path}")
    
    # Save predictions for analysis
    val_df = pd.read_csv(val_features_path)
    
    # Get probability indices more robustly
    class_to_idx = {cls: idx for idx, cls in enumerate(le.classes_)}
    prob_home_idx = class_to_idx.get('HOME_TEAM', 0)
    prob_draw_idx = class_to_idx.get('DRAW', 1)
    prob_away_idx = class_to_idx.get('AWAY_TEAM', 2)
    
    predictions_df = pd.DataFrame({
        'date': val_df['date'],
        'home_team': val_df['home_team'],
        'away_team': val_df['away_team'],
        'actual_winner': val_df['winner'],
        'predicted_winner': y_pred,
        'prob_home': y_pred_proba[:, prob_home_idx],
        'prob_draw': y_pred_proba[:, prob_draw_idx],
        'prob_away': y_pred_proba[:, prob_away_idx],
    })
    
    predictions_path = models_dir / "predictions_val.csv"
    predictions_df.to_csv(predictions_path, index=False)
    print(f"[OK] Predictions saved to {predictions_path}")


if __name__ == "__main__":
    main()


