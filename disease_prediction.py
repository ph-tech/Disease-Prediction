import os
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
import joblib

# Load data (robust path resolution)
base_dir = os.path.dirname(__file__)
candidates = [
    os.path.join(base_dir, 'improved_disease_dataset.csv'),
    os.path.expanduser('~/Downloads/improved_disease_dataset.csv'),
    os.path.join(base_dir, '..', 'Downloads', 'improved_disease_dataset.csv'),
]
dataset_path = None
for p in candidates:
    p = os.path.abspath(p)
    if os.path.exists(p):
        dataset_path = p
        break

if dataset_path is None:
    raise FileNotFoundError(
        "Dataset 'improved_disease_dataset.csv' not found. Place it in the project folder or ~/Downloads.\n"
        f"Tried paths: {', '.join(candidates)}"
    )

df = pd.read_csv(dataset_path)
print(f"Data loaded from: {dataset_path}")
print(df.head())

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum())

# Separate features (X) and target (y)
X = df.drop('disease', axis=1)
y = df['disease']

# Encode target labels to integers
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X.values)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
# convert y splits to pandas Series so we can call value_counts()
y_train = pd.Series(y_train)
y_test = pd.Series(y_test)

print(f"\nTraining set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train.values)
y_train_resampled = pd.Series(y_train_resampled)  # convert to Series for value_counts()
print(f"\nAfter SMOTE - Training set shape: {X_train_resampled.shape}")
print(f"Target distribution before SMOTE:\n{y_train.value_counts().sort_index()}")
print(f"Target distribution after SMOTE:\n{y_train_resampled.value_counts().sort_index()}")

# Train Logistic Regression model (multi-class) using OneVsRestClassifier
lr_base = LogisticRegression(random_state=42, max_iter=1000)
model = OneVsRestClassifier(lr_base)
model.fit(X_train_resampled, y_train_resampled)
print("\nLogistic Regression model trained successfully!")

# Hyperparameter tuning for Random Forest
rf_param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
rf_grid = GridSearchCV(RandomForestClassifier(random_state=42), rf_param_grid, cv=3, scoring='accuracy', n_jobs=-1)
rf_grid.fit(X_train_resampled, y_train_resampled)
rf_model = rf_grid.best_estimator_
print(f"Random Forest best params: {rf_grid.best_params_}")
print("Random Forest model trained successfully!")

# Train XGBoost model
xgb_model = XGBClassifier(random_state=42, n_estimators=100, use_label_encoder=False, eval_metric='mlogloss')
xgb_model.fit(X_train_resampled, y_train_resampled)
print("XGBoost model trained successfully!")

# Evaluate Logistic Regression on test set
y_pred_lr = model.predict(X_test)
accuracy_lr = accuracy_score(y_test, y_pred_lr)
precision_lr = precision_score(y_test, y_pred_lr, average='weighted', zero_division=0)
recall_lr = recall_score(y_test, y_pred_lr, average='weighted', zero_division=0)
f1_lr = f1_score(y_test, y_pred_lr, average='weighted', zero_division=0)

print(f"\nLogistic Regression Evaluation:")
print(f"Accuracy: {accuracy_lr:.4f}")
print(f"Precision: {precision_lr:.4f}")
print(f"Recall: {recall_lr:.4f}")
print(f"F1-score: {f1_lr:.4f}")

# Evaluate Random Forest on test set
y_pred_rf = rf_model.predict(X_test)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
precision_rf = precision_score(y_test, y_pred_rf, average='weighted', zero_division=0)
recall_rf = recall_score(y_test, y_pred_rf, average='weighted', zero_division=0)
f1_rf = f1_score(y_test, y_pred_rf, average='weighted', zero_division=0)

print(f"\nRandom Forest Evaluation:")
print(f"Accuracy: {accuracy_rf:.4f}")
print(f"Precision: {precision_rf:.4f}")
print(f"Recall: {recall_rf:.4f}")
print(f"F1-score: {f1_rf:.4f}")

# Save models and scaler
joblib.dump(model, 'disease_prediction_model_lr.joblib')
joblib.dump(rf_model, 'disease_prediction_model_rf.joblib')
joblib.dump(xgb_model, 'disease_prediction_model_xgb.joblib')
joblib.dump(scaler, 'scaler.joblib')
joblib.dump(label_encoder, 'label_encoder.joblib')
print("\nModels, scaler, and label encoder saved successfully!")

# Example prediction
print("\nExample prediction on first test sample:")
sample = X_test[0].reshape(1, -1)
pred_lr = model.predict(sample)
pred_rf = rf_model.predict(sample)
pred_xgb = xgb_model.predict(sample)
print(f"Logistic Regression Prediction: {label_encoder.inverse_transform([int(pred_lr[0])])[0]}")
print(f"Random Forest Prediction: {label_encoder.inverse_transform([int(pred_rf[0])])[0]}")
print(f"XGBoost Prediction: {label_encoder.inverse_transform([int(pred_xgb[0])])[0]}")
