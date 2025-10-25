"""
Train and save the asteroid classification model
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.impute import SimpleImputer
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_preprocess_data(filepath):
    """Load and preprocess the asteroid data"""
    print("Loading data...")
    df = pd.read_csv(filepath)
    
    print("Preprocessing data...")
    df_processed = df.copy()
    
    # Handle missing values
    numerical_cols = df_processed.select_dtypes(include=[np.number]).columns
    numerical_cols = [col for col in numerical_cols if col != 'Hazardous']
    
    imputer = SimpleImputer(strategy='median')
    df_processed[numerical_cols] = imputer.fit_transform(df_processed[numerical_cols])
    
    # Handle categorical columns
    categorical_cols = df_processed.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col != 'Name']
    
    le = LabelEncoder()
    for col in categorical_cols:
        if col in df_processed.columns:
            df_processed[col] = df_processed[col].fillna('Unknown')
            df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    
    # Feature engineering
    if 'Miss Dist.(Astronomical)' in df_processed.columns:
        df_processed['log_miss_distance'] = np.log1p(df_processed['Miss Dist.(Astronomical)'])
    
    if 'Relative Velocity km per hr' in df_processed.columns:
        df_processed['log_velocity'] = np.log1p(df_processed['Relative Velocity km per hr'])
    
    if 'Semi Major Axis' in df_processed.columns:
        df_processed['log_semi_major'] = np.log1p(df_processed['Semi Major Axis'])
    
    # Select features
    exclude_cols = ['Name', 'Hazardous']
    feature_cols = [col for col in df_processed.columns if col not in exclude_cols]
    
    # Remove columns with too many missing values (>50%)
    feature_cols = [col for col in feature_cols if df_processed[col].isnull().sum() / len(df_processed) < 0.5]
    
    # Ensure all features are numeric
    numeric_feature_cols = []
    for col in feature_cols:
        if df_processed[col].dtype in ['int64', 'float64']:
            numeric_feature_cols.append(col)
        else:
            df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
            if df_processed[col].dtype in ['int64', 'float64']:
                numeric_feature_cols.append(col)
    
    feature_cols = numeric_feature_cols
    
    # Prepare data
    X = df_processed[feature_cols]
    y = df_processed['Hazardous']
    
    # Handle any remaining NaN values
    X = X.fillna(X.median())
    
    print(f"Selected {len(feature_cols)} features for modeling")
    print(f"Features: {feature_cols}")
    
    return X, y, feature_cols

def train_model(X, y, feature_cols):
    """Train the Random Forest model"""
    print("Training model...")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return model, scaler, feature_cols

def save_model(model, scaler, feature_cols):
    """Save the trained model and scaler"""
    print("Saving model...")
    
    # Save the model
    joblib.dump(model, 'asteroid_model.pkl')
    
    # Save the scaler
    joblib.dump(scaler, 'asteroid_scaler.pkl')
    
    # Save feature names
    joblib.dump(feature_cols, 'asteroid_features.pkl')
    
    print("Model saved successfully!")
    print("Files created:")
    print("- asteroid_model.pkl")
    print("- asteroid_scaler.pkl") 
    print("- asteroid_features.pkl")

def main():
    """Main training function"""
    print("ASTEROID HAZARD CLASSIFICATION - MODEL TRAINING")
    print("=" * 50)
    
    # Load and preprocess data
    X, y, feature_cols = load_and_preprocess_data('dataset/dataset.csv')
    
    # Train model
    model, scaler, feature_cols = train_model(X, y, feature_cols)
    
    # Save model
    save_model(model, scaler, feature_cols)
    
    print("\nModel training completed successfully!")

if __name__ == "__main__":
    main()
