"""
Train LightGBM model for Premier League match prediction
"""
import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    log_loss, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
from imblearn.combine import SMOTETomek, SMOTEENN
from imblearn.under_sampling import RandomUnderSampler
import pickle
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')


def prepare_data(train_features_path: str, val_features_path: str, 
                 min_feature_importance: float = 0.0, random_seed: int = 42,
                 sampling_method: str = None, sampling_ratio: dict = None):
    """
    Load and prepare training data with improved preprocessing.
    
    Args:
        train_features_path: Path to training features CSV
        val_features_path: Path to validation features CSV
        min_feature_importance: Minimum importance threshold for feature selection (0 = no filtering)
        random_seed: Random seed for reproducibility
    """
    print("Loading features...")
    train_df = pd.read_csv(train_features_path)
    val_df = pd.read_csv(val_features_path)
    
    # Data validation
    if len(train_df) == 0:
        raise ValueError("Training dataset is empty!")
    if len(val_df) == 0:
        raise ValueError("Validation dataset is empty!")
    
    # Feature columns (exclude target and metadata)
    exclude_cols = ['date', 'home_team', 'away_team', 'season_year', 'winner', 'home_goals', 'away_goals']
    feature_cols = [col for col in train_df.columns if col not in exclude_cols]
    
    if len(feature_cols) == 0:
        raise ValueError("No feature columns found!")
    
    # Check for missing target values
    if train_df['winner'].isna().any():
        print("Warning: Found missing target values in training data. Dropping rows...")
        train_df = train_df.dropna(subset=['winner'])
    if val_df['winner'].isna().any():
        print("Warning: Found missing target values in validation data. Dropping rows...")
        val_df = val_df.dropna(subset=['winner'])
    
    # Prepare training data with better imputation
    X_train = train_df[feature_cols].copy()
    X_val = val_df[feature_cols].copy()
    
    # Smart imputation: use median for numeric, mode for categorical
    for col in feature_cols:
        if X_train[col].dtype in ['int64', 'float64']:
            # Numeric: use median from training set
            median_val = X_train[col].median()
            if pd.isna(median_val):
                median_val = 0
            X_train[col] = X_train[col].fillna(median_val)
            X_val[col] = X_val[col].fillna(median_val)
        else:
            # Categorical: use mode from training set
            mode_val = X_train[col].mode()
            fill_val = mode_val[0] if len(mode_val) > 0 else 0
            X_train[col] = X_train[col].fillna(fill_val)
            X_val[col] = X_val[col].fillna(fill_val)
    
    y_train = train_df['winner']
    y_val = val_df['winner']
    
    # Check class distribution
    print("\nClass distribution (Training):")
    print(y_train.value_counts().sort_index())
    print("\nClass distribution (Validation):")
    print(y_val.value_counts().sort_index())
    
    # Encode labels
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    y_val_encoded = le.transform(y_val)
    
    # Ensure validation set has all classes from training
    train_classes = set(le.classes_)
    val_classes = set(y_val.unique())
    if not val_classes.issubset(train_classes):
        missing = val_classes - train_classes
        print(f"Warning: Validation set contains classes not in training: {missing}")
    
    # Apply sampling if specified
    if sampling_method and sampling_method != 'none':
        print(f"\nApplying {sampling_method} sampling...")
        X_train, y_train_encoded = apply_sampling(
            X_train, y_train_encoded, sampling_method, sampling_ratio, random_seed
        )
        print(f"After sampling - Training samples: {len(X_train)}")
        print("Class distribution after sampling:")
        unique, counts = np.unique(y_train_encoded, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  Class {u} ({le.inverse_transform([u])[0]}): {c}")
    
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Features: {len(feature_cols)}")
    print(f"Classes: {le.classes_}")
    
    return X_train, y_train_encoded, X_val, y_val_encoded, y_train, y_val, feature_cols, le


def apply_sampling(X_train, y_train, method: str, sampling_ratio: dict = None, random_seed: int = 42):
    """
    Apply various sampling techniques to balance classes.
    
    Args:
        X_train: Training features
        y_train: Training labels (encoded)
        method: Sampling method ('smote', 'adasyn', 'random_oversample', 'smote_tomek', 'smote_enn', 'random_undersample')
        sampling_ratio: Dict specifying target ratios for each class (e.g., {0: 1000, 1: 1000, 2: 1000})
        random_seed: Random seed
    """
    np.random.seed(random_seed)
    
    if method == 'smote':
        # SMOTE: Synthetic Minority Oversampling Technique
        if sampling_ratio:
            smote = SMOTE(sampling_strategy=sampling_ratio, random_state=random_seed, k_neighbors=3)
        else:
            # Default: balance all classes to majority
            smote = SMOTE(random_state=random_seed, k_neighbors=3)
        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
        
    elif method == 'adasyn':
        # ADASYN: Adaptive Synthetic Sampling
        if sampling_ratio:
            adasyn = ADASYN(sampling_strategy=sampling_ratio, random_state=random_seed, n_neighbors=3)
        else:
            adasyn = ADASYN(random_state=random_seed, n_neighbors=3)
        X_resampled, y_resampled = adasyn.fit_resample(X_train, y_train)
        
    elif method == 'random_oversample':
        # Random Oversampling
        if sampling_ratio:
            ros = RandomOverSampler(sampling_strategy=sampling_ratio, random_state=random_seed)
        else:
            ros = RandomOverSampler(random_state=random_seed)
        X_resampled, y_resampled = ros.fit_resample(X_train, y_train)
        
    elif method == 'smote_tomek':
        # SMOTE + Tomek Links (combines oversampling and cleaning)
        if sampling_ratio:
            smote_tomek = SMOTETomek(sampling_strategy=sampling_ratio, random_state=random_seed)
        else:
            smote_tomek = SMOTETomek(random_state=random_seed)
        X_resampled, y_resampled = smote_tomek.fit_resample(X_train, y_train)
        
    elif method == 'smote_enn':
        # SMOTE + Edited Nearest Neighbours (combines oversampling and cleaning)
        if sampling_ratio:
            smote_enn = SMOTEENN(sampling_strategy=sampling_ratio, random_state=random_seed)
        else:
            smote_enn = SMOTEENN(random_state=random_seed)
        X_resampled, y_resampled = smote_enn.fit_resample(X_train, y_train)
        
    elif method == 'random_undersample':
        # Random Undersampling (reduces majority class)
        if sampling_ratio:
            rus = RandomUnderSampler(sampling_strategy=sampling_ratio, random_state=random_seed)
        else:
            rus = RandomUnderSampler(random_state=random_seed)
        X_resampled, y_resampled = rus.fit_resample(X_train, y_train)
        
    else:
        raise ValueError(f"Unknown sampling method: {method}")
    
    return X_resampled, y_resampled


def train_lightgbm(X_train, y_train, X_val, y_val, feature_cols, 
                   random_seed: int = 42, class_weight: dict = None):
    """
    Train LightGBM model with hyperparameters tuned for football prediction.
    
    Args:
        X_train: Training features
        y_train: Training labels (encoded)
        X_val: Validation features
        y_val: Validation labels (encoded)
        feature_cols: List of feature column names
        random_seed: Random seed for reproducibility
        class_weight: Optional class weights for handling imbalance
    """
    
    # Determine number of classes
    num_classes = len(np.unique(y_train))
    
    # LightGBM parameters optimized for multi-class classification
    params = {
        'objective': 'multiclass',
        'num_class': num_classes,
        'metric': 'multi_logloss',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'max_depth': 7,
        'min_data_in_leaf': 20,
        'lambda_l1': 0.1,
        'lambda_l2': 0.1,
        'random_state': random_seed,
        'force_col_wise': True,  # For reproducibility
    }
    
    # Handle class weights using sample weights (LightGBM doesn't support class_weight in params)
    sample_weights = None
    if class_weight is not None:
        # Use provided class weights
        sample_weights = np.array([class_weight[y] for y in y_train])
        print(f"Using provided class weights: {class_weight}")
    else:
        # Calculate balanced class weights automatically
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weight_dict = dict(zip(classes, weights))
        sample_weights = np.array([class_weight_dict[y] for y in y_train])
        print(f"Calculated balanced class weights: {class_weight_dict}")
    
    # Enable automatic class balancing
    params['is_unbalance'] = True
    
    # Create datasets with sample weights
    train_data = lgb.Dataset(X_train, label=y_train, weight=sample_weights)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    print("\n" + "="*50)
    print("TRAINING LIGHTGBM MODEL")
    print("="*50)
    print(f"Random seed: {random_seed}")
    print(f"Number of classes: {num_classes}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Features: {len(feature_cols)}")
    print(f"\nKey parameters:")
    print(f"  Learning rate: {params['learning_rate']}")
    print(f"  Max depth: {params['max_depth']}")
    print(f"  Num leaves: {params['num_leaves']}")
    print(f"  Min data in leaf: {params['min_data_in_leaf']}")
    
    # Train model
    model = lgb.train(
        params,
        train_data,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        num_boost_round=1000,  # Increased max rounds
        callbacks=[
            lgb.early_stopping(stopping_rounds=50, verbose=True),
            lgb.log_evaluation(period=50)
        ]
    )
    
    print(f"\nTraining completed at iteration {model.best_iteration}")
    
    return model


def find_optimal_thresholds(y_val, y_pred_proba, label_encoder, metric='f1_macro'):
    """
    Find optimal probability thresholds for each class to improve class balance.
    
    Args:
        y_val: True labels (encoded)
        y_pred_proba: Prediction probabilities
        label_encoder: Label encoder
        metric: Metric to optimize ('f1_macro', 'recall_macro', 'balanced_accuracy')
    
    Returns:
        Optimal thresholds for each class
    """
    from sklearn.metrics import f1_score, recall_score, balanced_accuracy_score
    
    num_classes = len(label_encoder.classes_)
    best_thresholds = np.ones(num_classes) / num_classes  # Default: equal thresholds
    
    # Try different threshold combinations
    threshold_candidates = np.arange(0.1, 0.9, 0.05)
    best_score = -1
    
    for t0 in threshold_candidates:
        for t1 in threshold_candidates:
            if num_classes == 3:
                thresholds = np.array([t0, t1, 1 - t0 - t1])
                if thresholds.min() < 0:
                    continue
            else:
                thresholds = np.array([t0, 1 - t0])
            
            # Normalize thresholds
            thresholds = thresholds / thresholds.sum()
            
            # Apply thresholds
            y_pred_thresh = np.argmax(y_pred_proba / thresholds, axis=1)
            
            # Calculate score
            if metric == 'f1_macro':
                score = f1_score(y_val, y_pred_thresh, average='macro', zero_division=0)
            elif metric == 'recall_macro':
                score = recall_score(y_val, y_pred_thresh, average='macro', zero_division=0)
            elif metric == 'balanced_accuracy':
                score = balanced_accuracy_score(y_val, y_pred_thresh)
            else:
                score = f1_score(y_val, y_pred_thresh, average='macro', zero_division=0)
            
            if score > best_score:
                best_score = score
                best_thresholds = thresholds
    
    return best_thresholds


def evaluate_model(model, X_val, y_val, y_val_original, label_encoder, use_threshold_tuning: bool = False):
    """
    Evaluate model performance with comprehensive metrics.
    
    Returns:
        y_pred_labels: Predicted class labels
        y_pred_proba: Prediction probabilities
        metrics: Dictionary of evaluation metrics
    """
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    # Predictions
    y_pred_proba = model.predict(X_val, num_iteration=model.best_iteration)
    
    # Apply threshold tuning if enabled
    if use_threshold_tuning:
        print("\nFinding optimal thresholds for class balance...")
        optimal_thresholds = find_optimal_thresholds(y_val, y_pred_proba, label_encoder)
        print(f"Optimal thresholds: {optimal_thresholds}")
        # Adjust predictions using thresholds
        y_pred_proba_adjusted = y_pred_proba / optimal_thresholds
        y_pred_proba_adjusted = y_pred_proba_adjusted / y_pred_proba_adjusted.sum(axis=1, keepdims=True)
        y_pred = np.argmax(y_pred_proba_adjusted, axis=1)
    else:
        y_pred = np.argmax(y_pred_proba, axis=1)
    
    y_pred_labels = label_encoder.inverse_transform(y_pred)
    
    # Calculate metrics
    accuracy = accuracy_score(y_val, y_pred)
    logloss = log_loss(y_val, y_pred_proba)
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Log Loss: {logloss:.4f}")
    
    # Per-class accuracy
    print(f"\nPer-Class Accuracy:")
    for i, class_name in enumerate(label_encoder.classes_):
        class_mask = (y_val == i)
        if class_mask.sum() > 0:
            class_acc = accuracy_score(y_val[class_mask], y_pred[class_mask])
            print(f"  {class_name}: {class_acc:.4f} ({class_acc*100:.2f}%) - {class_mask.sum()} samples")
    
    # Try ROC-AUC (one-vs-rest for multiclass)
    try:
        if len(label_encoder.classes_) > 2:
            roc_auc = roc_auc_score(y_val, y_pred_proba, multi_class='ovr', average='weighted')
            print(f"  ROC-AUC (weighted, one-vs-rest): {roc_auc:.4f}")
        else:
            roc_auc = roc_auc_score(y_val, y_pred_proba[:, 1])
            print(f"  ROC-AUC: {roc_auc:.4f}")
    except Exception as e:
        print(f"  ROC-AUC: Could not calculate ({str(e)})")
        roc_auc = None
    
    # Classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_val_original, y_pred_labels, 
                                target_names=label_encoder.classes_,
                                digits=4))
    
    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_val_original, y_pred_labels, labels=label_encoder.classes_)
    cm_df = pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_)
    print(cm_df)
    
    # Normalized confusion matrix
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized_df = pd.DataFrame(
        cm_normalized, 
        index=label_encoder.classes_, 
        columns=label_encoder.classes_
    )
    print("\nNormalized Confusion Matrix (row percentages):")
    print(cm_normalized_df.round(3))
    
    # Feature importance
    print("\n" + "="*50)
    print("TOP 20 MOST IMPORTANT FEATURES")
    print("="*50)
    feature_importance = pd.DataFrame({
        'feature': X_val.columns,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    
    print(feature_importance.head(20).to_string(index=False))
    
    # Store metrics
    metrics = {
        'accuracy': accuracy,
        'log_loss': logloss,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'feature_importance': feature_importance
    }
    
    return y_pred_labels, y_pred_proba, metrics


def main(random_seed: int = 42, sampling_method: str = 'smote', 
         use_threshold_tuning: bool = True, use_ensemble: bool = False):
    """
    Main training pipeline with improved error handling and logging.
    
    Args:
        random_seed: Random seed for reproducibility
        sampling_method: Sampling method ('smote', 'adasyn', 'random_oversample', 
                        'smote_tomek', 'smote_enn', 'random_undersample', 'none')
        use_threshold_tuning: Whether to use threshold tuning for better class balance
        use_ensemble: Whether to train ensemble of models with different sampling
    """
    # Set random seeds for reproducibility
    np.random.seed(random_seed)
    
    print("="*60)
    print("PREMIER LEAGUE MATCH PREDICTION - MODEL TRAINING")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Random seed: {random_seed}")
    
    features_dir = Path("features")
    train_features_path = features_dir / "train_features.csv"
    val_features_path = features_dir / "val_features.csv"
    
    # Check if features exist
    if not train_features_path.exists() or not val_features_path.exists():
        print("\n[ERROR] Feature files not found!")
        print(f"   Expected: {train_features_path}")
        print(f"   Expected: {val_features_path}")
        print("   Please run feature_engineering.py first.")
        return
    
    try:
        # Prepare data
        print("\n" + "-"*60)
        print("STEP 1: DATA PREPARATION")
        print("-"*60)
        X_train, y_train, X_val, y_val, y_train_orig, y_val_orig, feature_cols, le = prepare_data(
            train_features_path, val_features_path, random_seed=random_seed,
            sampling_method=sampling_method
        )
        
        # Train model(s)
        print("\n" + "-"*60)
        print("STEP 2: MODEL TRAINING")
        print("-"*60)
        
        if use_ensemble:
            # Train ensemble with different sampling strategies
            print("Training ensemble of models...")
            models = []
            sampling_methods = ['smote', 'adasyn', 'random_oversample'] if sampling_method == 'ensemble' else [sampling_method]
            
            for samp_method in sampling_methods:
                print(f"\nTraining model with {samp_method}...")
                X_train_ens, y_train_ens, _, _, _, _, _, _ = prepare_data(
                    train_features_path, val_features_path, random_seed=random_seed,
                    sampling_method=samp_method
                )
                model_ens = train_lightgbm(X_train_ens, y_train_ens, X_val, y_val, feature_cols,
                                          random_seed=random_seed, class_weight=None)
                models.append(model_ens)
            
            # Create ensemble predictions (average probabilities)
            print("\nGenerating ensemble predictions...")
            y_pred_proba_list = [m.predict(X_val, num_iteration=m.best_iteration) for m in models]
            y_pred_proba = np.mean(y_pred_proba_list, axis=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            y_pred_labels = le.inverse_transform(y_pred)
            
            # Use first model for evaluation display (they're similar)
            model = models[0]
        else:
            model = train_lightgbm(X_train, y_train, X_val, y_val, feature_cols, 
                                   random_seed=random_seed, class_weight=None)  # None = auto-calculate
        
        # Evaluate
        print("\n" + "-"*60)
        print("STEP 3: MODEL EVALUATION")
        print("-"*60)
        if use_ensemble:
            # Manual evaluation for ensemble
            from sklearn.metrics import accuracy_score, log_loss
            accuracy = accuracy_score(y_val, y_pred)
            logloss = log_loss(y_val, y_pred_proba)
            print(f"\nEnsemble Metrics:")
            print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            print(f"  Log Loss: {logloss:.4f}")
            metrics = {'accuracy': accuracy, 'log_loss': logloss}
        else:
            y_pred_labels, y_pred_proba, metrics = evaluate_model(
                model, X_val, y_val, y_val_orig, le, use_threshold_tuning=use_threshold_tuning
            )
            y_pred = le.transform(y_pred_labels)
        
        # Save model
        print("\n" + "-"*60)
        print("STEP 4: SAVING MODEL")
        print("-"*60)
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        # Add timestamp to model files for versioning
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_path = models_dir / f"lightgbm_model_{timestamp}.txt"
        encoder_path = models_dir / f"label_encoder_{timestamp}.pkl"
        
        # Also save as latest
        model_path_latest = models_dir / "lightgbm_model.txt"
        encoder_path_latest = models_dir / "label_encoder.pkl"
        
        model.save_model(str(model_path))
        model.save_model(str(model_path_latest))
        with open(encoder_path, 'wb') as f:
            pickle.dump(le, f)
        with open(encoder_path_latest, 'wb') as f:
            pickle.dump(le, f)
        
        print(f"[OK] Model saved to {model_path}")
        print(f"[OK] Model saved to {model_path_latest} (latest)")
        print(f"[OK] Label encoder saved to {encoder_path}")
        print(f"[OK] Label encoder saved to {encoder_path_latest} (latest)")
        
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
            'predicted_winner': y_pred_labels,
            'prob_home': y_pred_proba[:, prob_home_idx] if prob_home_idx < y_pred_proba.shape[1] else 0,
            'prob_draw': y_pred_proba[:, prob_draw_idx] if prob_draw_idx < y_pred_proba.shape[1] else 0,
            'prob_away': y_pred_proba[:, prob_away_idx] if prob_away_idx < y_pred_proba.shape[1] else 0,
        })
        
        predictions_path = models_dir / f"predictions_val_{timestamp}.csv"
        predictions_path_latest = models_dir / "predictions_val.csv"
        predictions_df.to_csv(predictions_path, index=False)
        predictions_df.to_csv(predictions_path_latest, index=False)
        print(f"[OK] Predictions saved to {predictions_path}")
        print(f"[OK] Predictions saved to {predictions_path_latest} (latest)")
        
        # Save metrics summary
        metrics_summary = {
            'timestamp': timestamp,
            'accuracy': float(metrics['accuracy']),
            'log_loss': float(metrics['log_loss']),
            'roc_auc': float(metrics['roc_auc']) if metrics['roc_auc'] is not None else None,
            'best_iteration': int(model.best_iteration),
            'num_features': len(feature_cols),
            'num_train_samples': len(X_train),
            'num_val_samples': len(X_val),
        }
        
        import json
        metrics_path = models_dir / f"metrics_{timestamp}.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics_summary, f, indent=2)
        print(f"[OK] Metrics saved to {metrics_path}")
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Final Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Final Log Loss: {metrics['log_loss']:.4f}")
        
    except Exception as e:
        print(f"\n[ERROR] Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    import sys
    
    # Set random seed for reproducibility
    RANDOM_SEED = 42
    
    # Parse command line arguments for sampling method
    sampling_method = 'smote'  # Default: SMOTE
    use_threshold_tuning = True
    use_ensemble = False
    
    if len(sys.argv) > 1:
        sampling_method = sys.argv[1].lower()
    if len(sys.argv) > 2:
        use_threshold_tuning = sys.argv[2].lower() in ['true', '1', 'yes']
    if len(sys.argv) > 3:
        use_ensemble = sys.argv[3].lower() in ['true', '1', 'yes']
    
    print(f"\nConfiguration:")
    print(f"  Sampling method: {sampling_method}")
    print(f"  Threshold tuning: {use_threshold_tuning}")
    print(f"  Ensemble: {use_ensemble}")
    print(f"\nAvailable sampling methods:")
    print(f"  - smote (default): Synthetic Minority Oversampling")
    print(f"  - adasyn: Adaptive Synthetic Sampling")
    print(f"  - random_oversample: Random Oversampling")
    print(f"  - smote_tomek: SMOTE + Tomek Links")
    print(f"  - smote_enn: SMOTE + Edited Nearest Neighbours")
    print(f"  - random_undersample: Random Undersampling")
    print(f"  - none: No sampling (use class weights only)")
    
    main(random_seed=RANDOM_SEED, sampling_method=sampling_method,
         use_threshold_tuning=use_threshold_tuning, use_ensemble=use_ensemble)


