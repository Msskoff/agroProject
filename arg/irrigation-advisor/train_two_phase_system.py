import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_recall_curve, roc_curve, roc_auc_score, f1_score,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

sns.set_style("whitegrid")


def load_data(filename='data/synthetic_irrigation_data.csv'):
    """Load the synthetic irrigation dataset."""
    print("="*70)
    print("LOADING SYNTHETIC IRRIGATION DATASET")
    print("="*70)
    
    df = pd.read_csv(filename, parse_dates=['timestamp'])
    
    print(f"✓ Loaded dataset: {len(df):,} records")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nDate range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    return df


def create_features(df):
    """Create additional features from the data."""
    print("\n" + "="*70)
    print("FEATURE ENGINEERING")
    print("="*70)
    
    df = df.copy()
    
    # Extract time-based features
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df['is_morning'] = ((df['hour'] >= 5) & (df['hour'] <= 9)).astype(int)
    df['is_evening'] = ((df['hour'] >= 17) & (df['hour'] <= 21)).astype(int)
    df['is_good_irrigation_time'] = (df['is_morning'] | df['is_evening']).astype(int)
    
    # Moisture trend features (rolling windows)
    df['moisture_rolling_3h'] = df['soil_moisture'].rolling(window=3, min_periods=1).mean()
    df['moisture_rolling_6h'] = df['soil_moisture'].rolling(window=6, min_periods=1).mean()
    df['moisture_change_1h'] = df['soil_moisture'].diff(1).fillna(0)
    df['moisture_change_3h'] = df['soil_moisture'].diff(3).fillna(0)
    
    # Temperature-humidity interaction
    df['temp_humidity_interaction'] = df['temperature'] * (100 - df['humidity']) / 100
    
    # Moisture deficit (from ideal 80%)
    df['moisture_deficit'] = 80 - df['soil_moisture']
    
    # Time since last irrigation (simplified)
    df['hours_since_irrigation'] = 0
    last_irrigation_idx = -100
    for i in range(len(df)):
        if df.loc[i, 'irrigate'] == 1:
            last_irrigation_idx = i
        df.loc[i, 'hours_since_irrigation'] = min(i - last_irrigation_idx, 48)
    
    print("✓ Created features:")
    print("  - Time-based: hour, day_of_week, irrigation_time_flags")
    print("  - Moisture trends: rolling averages, change rates")
    print("  - Interactions: temp-humidity, moisture deficit")
    print("  - Historical: hours since last irrigation")
    
    return df


def analyze_data(df):
    """Analyze and visualize the dataset."""
    print("\n" + "="*70)
    print("DATA ANALYSIS")
    print("="*70)
    
    # Irrigation distribution
    irr_counts = df['irrigate'].value_counts()
    print(f"\nIrrigation Distribution:")
    print(f"  No Irrigation: {irr_counts.get(0, 0):,} ({irr_counts.get(0, 0)/len(df)*100:.2f}%)")
    print(f"  Irrigation:    {irr_counts.get(1, 0):,} ({irr_counts.get(1, 0)/len(df)*100:.2f}%)")
    
    # Feature statistics by irrigation status
    for status in [0, 1]:
        subset = df[df['irrigate'] == status]
        status_name = "No Irrigation" if status == 0 else "Irrigation"
        print(f"\n{status_name}:")
        print(f"  Soil Moisture: {subset['soil_moisture'].mean():.2f}% ± {subset['soil_moisture'].std():.2f}")
        print(f"  Temperature:   {subset['temperature'].mean():.2f}°C ± {subset['temperature'].std():.2f}")
        print(f"  Humidity:      {subset['humidity'].mean():.2f}% ± {subset['humidity'].std():.2f}")


def train_phase1_classifier(df):
    """Phase 1: Train classification model to predict whether to irrigate."""
    print("\n" + "="*70)
    print("PHASE 1: CLASSIFICATION (IRRIGATE YES/NO)")
    print("="*70)
    
    # Select features for Phase 1 - ONLY RAW SENSORS + TIME
    # Removed derived features that leak information!
    feature_cols = [
        'soil_moisture', 
        'temperature', 
        'humidity',
        'hour',
        'moisture_rolling_3h',
        'moisture_change_1h',
        'temp_humidity_interaction'
    ]
    
    X = df[feature_cols].values
    y = df['irrigate'].values
    
    print(f"\nFeatures ({len(feature_cols)}): {', '.join(feature_cols)}")
    print(f"Target: Irrigate (0=No, 1=Yes)")
    print(f"Total samples: {len(X):,}")
    print(f"Positive class: {sum(y):,} ({sum(y)/len(y)*100:.2f}%)")
    
    # Time-based split
    split_idx = int(len(X) * 0.7)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"\nTime-based split: Train={len(X_train):,}, Test={len(X_test):,}")
    
    # Train models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42, class_weight='balanced'),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n{'─'*70}")
        print(f"Training: {name}")
        
        model.fit(X_train, y_train)
        
        y_pred_test = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        acc = accuracy_score(y_test, y_pred_test)
        f1 = f1_score(y_test, y_pred_test)
        
        print(f"  Accuracy: {acc*100:.2f}%")
        print(f"  F1 Score: {f1:.4f}")
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred_test, target_names=['No Irrigate', 'Irrigate'], digits=4))
        
        cm = confusion_matrix(y_test, y_pred_test)
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            top_features = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)[:5]
            print(f"\nTop 5 Features:")
            for feat, imp in top_features:
                print(f"  {feat}: {imp:.4f}")
        
        results[name] = {
            'model': model,
            'accuracy': acc,
            'f1': f1,
            'y_pred_test': y_pred_test,
            'y_pred_proba': y_pred_proba,
            'confusion_matrix': cm,
            'feature_names': feature_cols
        }
    
    best_model_name = max(results.keys(), key=lambda k: results[k]['f1'])
    print(f"\n{'═'*70}")
    print(f"BEST MODEL: {best_model_name} (F1={results[best_model_name]['f1']:.4f})")
    print(f"{'═'*70}")
    
    return results, X_test, y_test, best_model_name


def train_phase2_regressor(df):
    """Phase 2: Train regression model to predict irrigation volume."""
    print("\n" + "="*70)
    print("PHASE 2: REGRESSION (IRRIGATION VOLUME)")
    print("="*70)
    
    # Only use records where irrigation occurred
    df_irrigated = df[df['irrigate'] == 1].copy()
    
    if len(df_irrigated) < 10:
        print("ERROR: Not enough irrigation events!")
        return None, None, None, None
    
    print(f"Using {len(df_irrigated):,} irrigation events")
    
    # Features for volume prediction - ONLY RAW SENSORS
    feature_cols = [
        'soil_moisture', 
        'temperature', 
        'humidity',
        'temp_humidity_interaction'
    ]
    
    X = df_irrigated[feature_cols].values
    y = df_irrigated['irrigation_volume'].values
    
    print(f"\nFeatures: {', '.join(feature_cols)}")
    print(f"Target: Irrigation Volume (liters)")
    
    # Split
    split_idx = int(len(X) * 0.7)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    print(f"Split: Train={len(X_train)}, Test={len(X_test)}")
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42)
    
    print(f"\nTraining Random Forest Regressor...")
    model.fit(X_train, y_train)
    
    y_pred_test = model.predict(X_test)
    y_pred_train = model.predict(X_train)
    
    # Metrics
    mae = mean_absolute_error(y_test, y_pred_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    r2 = r2_score(y_test, y_pred_test)
    
    print(f"\nPerformance:")
    print(f"  MAE:  {mae:.2f} liters")
    print(f"  RMSE: {rmse:.2f} liters")
    print(f"  R²:   {r2:.4f}")
    
    # Feature importance
    importances = model.feature_importances_
    top_features = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    print(f"\nFeature Importance:")
    for feat, imp in top_features:
        print(f"  {feat}: {imp:.4f}")
    
    results = {
        'model': model,
        'mae': mae,
        'rmse': rmse,
        'r2': r2,
        'y_pred_test': y_pred_test,
        'y_pred_train': y_pred_train,
        'feature_names': feature_cols
    }
    
    return results, X_train, y_train, X_test, y_test


def visualize_results(phase1_results, phase2_results, df, 
                      X_test_p1, y_test_p1,
                      X_train_p2, y_train_p2, X_test_p2, y_test_p2):
    """Create visualizations."""
    print("\nGenerating visualizations...")
    
    # Phase 1 Visualization - 2x2 grid
    fig1 = plt.figure(figsize=(14, 10))
    gs1 = fig1.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    best_p1_name = max(phase1_results.keys(), key=lambda k: phase1_results[k]['f1'])
    best_p1 = phase1_results[best_p1_name]
    
    # 1. Confusion Matrix
    ax1 = fig1.add_subplot(gs1[0, 0])
    sns.heatmap(best_p1['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=ax1,
               xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    ax1.set_title(f'Confusion Matrix\n{best_p1_name}', fontweight='bold', fontsize=12)
    ax1.set_ylabel('True Label', fontweight='bold')
    ax1.set_xlabel('Predicted Label', fontweight='bold')
    
    # 2. ROC Curve
    ax2 = fig1.add_subplot(gs1[0, 1])
    fpr, tpr, _ = roc_curve(y_test_p1, best_p1['y_pred_proba'])
    auc = roc_auc_score(y_test_p1, best_p1['y_pred_proba'])
    ax2.plot(fpr, tpr, linewidth=2.5, label=f'AUC={auc:.3f}', color='#2E7D32')
    ax2.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random (0.5)')
    ax2.set_xlabel('False Positive Rate', fontweight='bold')
    ax2.set_ylabel('True Positive Rate', fontweight='bold')
    ax2.set_title('ROC Curve', fontweight='bold', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    # 3. Feature Importance
    ax3 = fig1.add_subplot(gs1[1, 0])
    importances = best_p1['model'].feature_importances_
    features = best_p1['feature_names']
    indices = np.argsort(importances)[::-1][:10]
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(indices)))
    ax3.barh(range(len(indices)), importances[indices], color=colors)
    ax3.set_yticks(range(len(indices)))
    ax3.set_yticklabels([features[i] for i in indices], fontsize=9)
    ax3.set_xlabel('Importance', fontweight='bold')
    ax3.set_title('Top 10 Features', fontweight='bold', fontsize=12)
    ax3.invert_yaxis()
    ax3.grid(True, alpha=0.3, axis='x')
    
    # 4. Model Comparison
    ax4 = fig1.add_subplot(gs1[1, 1])
    model_names = list(phase1_results.keys())
    accuracies = [phase1_results[name]['accuracy'] for name in model_names]
    f1_scores = [phase1_results[name]['f1'] for name in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    ax4.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8, color='#1976D2')
    ax4.bar(x + width/2, f1_scores, width, label='F1 Score', alpha=0.8, color='#FFA726')
    ax4.set_ylabel('Score', fontweight='bold')
    ax4.set_title('Model Comparison', fontweight='bold', fontsize=12)
    ax4.set_xticks(x)
    ax4.set_xticklabels(model_names, rotation=20, ha='right')
    ax4.legend(fontsize=10)
    ax4.set_ylim([0, 1.05])
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Phase 1: Classification Results', fontsize=14, fontweight='bold', y=0.995)
    plt.savefig('phase1_classification_results.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: phase1_classification_results.png")
    plt.close()
    
    # Phase 2 Visualization
    if phase2_results:
        fig2, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Actual vs Predicted
        axes[0, 0].scatter(y_test_p2, phase2_results['y_pred_test'], alpha=0.6, s=50)
        axes[0, 0].plot([y_test_p2.min(), y_test_p2.max()], [y_test_p2.min(), y_test_p2.max()], 
                       'r--', lw=2, label='Perfect Prediction')
        axes[0, 0].set_xlabel('Actual Volume (L)', fontweight='bold')
        axes[0, 0].set_ylabel('Predicted Volume (L)', fontweight='bold')
        axes[0, 0].set_title(f'Actual vs Predicted\nR²={phase2_results["r2"]:.4f}', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Residuals
        residuals = y_test_p2 - phase2_results['y_pred_test']
        axes[0, 1].scatter(phase2_results['y_pred_test'], residuals, alpha=0.6, s=50)
        axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0, 1].set_xlabel('Predicted Volume (L)', fontweight='bold')
        axes[0, 1].set_ylabel('Residuals (L)', fontweight='bold')
        axes[0, 1].set_title('Residual Plot', fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Feature Importance
        importances = phase2_results['model'].feature_importances_
        features = phase2_results['feature_names']
        indices = np.argsort(importances)[::-1]
        axes[1, 0].bar(range(len(importances)), importances[indices])
        axes[1, 0].set_xticks(range(len(importances)))
        axes[1, 0].set_xticklabels([features[i] for i in indices], rotation=45, ha='right')
        axes[1, 0].set_ylabel('Importance', fontweight='bold')
        axes[1, 0].set_title('Feature Importance (Phase 2)', fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, axis='y')
        
        # Error distribution
        axes[1, 1].hist(residuals, bins=20, edgecolor='black', alpha=0.7)
        axes[1, 1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1, 1].set_xlabel('Prediction Error (L)', fontweight='bold')
        axes[1, 1].set_ylabel('Frequency', fontweight='bold')
        axes[1, 1].set_title(f'Error Distribution\nMAE={phase2_results["mae"]:.2f}L', fontweight='bold')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('phase2_regression_results.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: phase2_regression_results.png")
        plt.close()


def main():
    """Main training pipeline."""
    print("\n" + "="*70)
    print("TWO-PHASE IRRIGATION PREDICTION SYSTEM")
    print("Synthetic Realistic Dataset")
    print("="*70)
    
    # Load data
    df = load_data()
    
    # Feature engineering
    df = create_features(df)
    
    # Analyze
    analyze_data(df)
    
    # Phase 1: Classification
    phase1_results, X_test_p1, y_test_p1, best_p1 = train_phase1_classifier(df)
    
    # Phase 2: Regression
    phase2_results, X_train_p2, y_train_p2, X_test_p2, y_test_p2 = train_phase2_regressor(df)
    
    # Visualizations
    visualize_results(phase1_results, phase2_results, df,
                     X_test_p1, y_test_p1,
                     X_train_p2, y_train_p2, X_test_p2, y_test_p2)
    
    # Summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*70)
    print(f"\nPHASE 1 (Classification):")
    print(f"  Best Model: {best_p1}")
    print(f"  Accuracy: {phase1_results[best_p1]['accuracy']*100:.2f}%")
    print(f"  F1 Score: {phase1_results[best_p1]['f1']:.4f}")
    
    if phase2_results:
        print(f"\nPHASE 2 (Regression):")
        print(f"  Model: Random Forest")
        print(f"  MAE:  {phase2_results['mae']:.2f} liters")
        print(f"  RMSE: {phase2_results['rmse']:.2f} liters")
        print(f"  R²:   {phase2_results['r2']:.4f}")
    
    print("\nGenerated Files:")
    print("  - phase1_classification_results.png")
    if phase2_results:
        print("  - phase2_regression_results.png")
    
    # Save models for inference
    print("\n" + "="*70)
    print("SAVING MODELS")
    print("="*70)
    
    import pickle
    
    # Save Phase 1 model
    model_data_p1 = {
        'model': phase1_results[best_p1]['model'],
        'features': ['soil_moisture', 'temperature', 'humidity', 
                    'hour', 'moisture_rolling_3h', 'moisture_change_1h',
                    'temp_humidity_interaction']
    }
    with open('model_phase1.pkl', 'wb') as f:
        pickle.dump(model_data_p1, f)
    print("✓ Phase 1 model saved to: model_phase1.pkl")
    
    # Save Phase 2 model
    if phase2_results:
        model_data_p2 = {
            'model': phase2_results['model'],
            'features': ['soil_moisture', 'temperature', 'humidity',
                        'temp_humidity_interaction']
        }
        with open('model_phase2.pkl', 'wb') as f:
            pickle.dump(model_data_p2, f)
        print("✓ Phase 2 model saved to: model_phase2.pkl")
    
    print("\nModels are ready for inference!")
    print("Use: python predict_irrigation.py")
    
    print("\n" + "="*70)
    
    return df, phase1_results, phase2_results


if __name__ == "__main__":
    df, phase1_results, phase2_results = main()
