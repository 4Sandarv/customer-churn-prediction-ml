# =============================================================================
# train_model.py — Telecom Customer Churn Prediction
# =============================================================================
#
# PURPOSE:
#   This script is the complete ML training pipeline for the churn prediction
#   system. It runs once locally (or in CI) to produce three serialised
#   artefacts that the Streamlit app loads at runtime:
#
#       models/churn_model.pkl      ← trained Random Forest classifier
#       models/scaler.pkl           ← fitted StandardScaler
#       models/label_encoders.pkl   ← dict of fitted LabelEncoders
#
# USAGE:
#   python train_model.py
#
# REQUIREMENTS:
#   pip install -r requirements.txt
#   Dataset must exist at: dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv
#
# PIPELINE STEPS:
#   1.  Load raw dataset
#   2.  Data cleaning & type casting
#   3.  Feature engineering (3 new features)
#   4.  Encode binary Yes/No columns
#   5.  Label-encode multi-class categoricals
#   6.  Train/test split (stratified 80/20)
#   7.  Standard-scale numerical features
#   8.  SMOTE — oversample minority class on train set only
#   9.  Train Logistic Regression (baseline model)
#   10. Train Random Forest (primary model)
#   11. Evaluate both models — accuracy, classification report, confusion matrix
#   12. Plot feature importances
#   13. Serialise artefacts with joblib
#
# =============================================================================

# ── Standard library ─────────────────────────────────────────────────────────
import os
import sys
import warnings
import time

warnings.filterwarnings('ignore')   # suppress sklearn/imblearn deprecation noise

# ── Data manipulation ─────────────────────────────────────────────────────────
import numpy  as np
import pandas as pd

# ── Visualisation ─────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')               # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import seaborn as sns

# ── Scikit-learn — preprocessing ──────────────────────────────────────────────
from sklearn.preprocessing    import LabelEncoder, StandardScaler
from sklearn.model_selection  import train_test_split, cross_val_score

# ── Scikit-learn — models ─────────────────────────────────────────────────────
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier

# ── Scikit-learn — evaluation ─────────────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    ConfusionMatrixDisplay,
)

# ── Imbalanced-learn — SMOTE ──────────────────────────────────────────────────
from imblearn.over_sampling import SMOTE

# ── Serialisation ─────────────────────────────────────────────────────────────
import joblib


# =============================================================================
# CONFIGURATION — all tuneable constants in one place
# =============================================================================

DATA_PATH    = 'dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv'
MODELS_DIR   = 'models'
IMAGES_DIR   = 'images'

# Serialisation paths
MODEL_PATH    = os.path.join(MODELS_DIR, 'churn_model.pkl')
SCALER_PATH   = os.path.join(MODELS_DIR, 'scaler.pkl')
ENCODERS_PATH = os.path.join(MODELS_DIR, 'label_encoders.pkl')

# Train/test split
TEST_SIZE    = 0.20      # 80 % train, 20 % test
RANDOM_STATE = 42        # fixed seed → fully reproducible runs

# Model hyperparameters
RF_N_ESTIMATORS   = 200   # more trees = more stable predictions; diminishing returns beyond ~300
RF_MAX_DEPTH      = 15    # controls overfitting; None = unlimited depth (tends to overfit)
RF_MIN_SAMPLES_SPLIT = 5  # minimum samples required to split a node
RF_MIN_SAMPLES_LEAF  = 2  # minimum samples required at a leaf node

LR_MAX_ITER       = 1000  # logistic regression needs more iterations on scaled data
LR_C              = 1.0   # inverse regularisation strength; smaller = stronger regularisation

# SMOTE
SMOTE_K_NEIGHBORS = 5     # number of nearest neighbours used to synthesise new samples


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def print_section(title: str) -> None:
    """Print a visually distinct section header for clean console output."""
    width = 70
    print('\n' + '=' * width)
    print(f'  {title}')
    print('=' * width)


def ensure_dirs() -> None:
    """Create output directories if they do not already exist."""
    for directory in [MODELS_DIR, IMAGES_DIR]:
        os.makedirs(directory, exist_ok=True)
        print(f'  ✔  Directory ready: {directory}/')


# =============================================================================
# STEP 1 — LOAD DATA
# =============================================================================

def load_data(path: str) -> pd.DataFrame:
    """
    Load the raw CSV from disk and return a working copy.

    We always work on a copy (df_raw.copy()) so the original DataFrame
    is preserved in memory for debugging — useful during development.

    Args:
        path: Relative or absolute path to the CSV file.

    Returns:
        pd.DataFrame: A copy of the raw dataset.

    Raises:
        FileNotFoundError: If the CSV does not exist at the given path.
    """
    print_section('STEP 1 — LOAD DATASET')

    if not os.path.exists(path):
        print(f'\n  ❌  Dataset not found at: {path}')
        print('      Download from: https://www.kaggle.com/datasets/blastchar/telco-customer-churn')
        print('      Place the CSV in the dataset/ folder and re-run.\n')
        sys.exit(1)

    df = pd.read_csv(path)
    print(f'  ✔  Loaded: {path}')
    print(f'  ✔  Shape : {df.shape[0]:,} rows × {df.shape[1]} columns')
    return df.copy()


# =============================================================================
# STEP 2 — DATA CLEANING
# =============================================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix structural data quality issues in the raw dataset.

    Issues addressed:
    ─────────────────
    1. TotalCharges stored as object (string) not float
       Root cause: new customers with tenure=0 have a blank string ' '
       instead of 0. pd.to_numeric(errors='coerce') converts blanks to NaN,
       then we fill with 0.0 (semantically correct — no charges yet).

    2. customerID is a unique row identifier with zero predictive power.
       Keeping it would cause a unique-column explosion and add noise.

    3. Leading/trailing whitespace in string columns can create phantom
       categories (e.g., 'Yes' vs 'Yes ') — we strip all string columns.

    Args:
        df: Raw DataFrame from load_data().

    Returns:
        pd.DataFrame: Cleaned DataFrame ready for encoding.
    """
    print_section('STEP 2 — DATA CLEANING')

    original_shape = df.shape

    # ── 2a. Fix TotalCharges: blank strings → NaN → 0.0 ──────────────────────
    blank_count = (df['TotalCharges'].astype(str).str.strip() == '').sum()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0.0, inplace=True)
    print(f'  ✔  TotalCharges: fixed {blank_count} blank strings → 0.0 (dtype: float64)')

    # ── 2b. Drop customerID ────────────────────────────────────────────────────
    df.drop(columns=['customerID'], inplace=True)
    print(f'  ✔  Dropped: customerID (unique identifier, not a feature)')

    # ── 2c. Strip whitespace from all string columns ──────────────────────────
    str_cols = df.select_dtypes(include='object').columns
    for col in str_cols:
        df[col] = df[col].str.strip()
    print(f'  ✔  Stripped whitespace from {len(str_cols)} string columns')

    # ── 2d. Encode target variable: Churn Yes/No → 1/0 ───────────────────────
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0}).astype(int)
    churn_rate = df['Churn'].mean() * 100
    print(f'  ✔  Target encoded: Churn → 1/0  (churn rate: {churn_rate:.2f}%)')

    # ── 2e. Sanity check — no remaining nulls ─────────────────────────────────
    null_total = df.isnull().sum().sum()
    print(f'  ✔  Null values remaining: {null_total}')
    print(f'  ✔  Shape after cleaning: {df.shape[0]:,} rows × {df.shape[1]} columns'
          f'  (removed {original_shape[1] - df.shape[1]} columns)')

    return df


# =============================================================================
# STEP 3 — FEATURE ENGINEERING
# =============================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create three new derived features that encode domain knowledge.

    Why engineer features at all?
    ──────────────────────────────
    Raw features are sometimes too granular or too abstract for a model to
    capture a relationship efficiently. Engineered features compress domain
    knowledge into a form the model can exploit directly, often improving
    both accuracy and interpretability.

    Features created:
    ─────────────────
    1. tenure_group (ordinal int 0–3)
       Customers in their first year behave very differently from loyal
       5-year customers. Binning tenure captures these natural lifecycle
       stages as a categorical signal.
           0 = New       (0–12 months)
           1 = Growing   (13–24 months)
           2 = Established (25–48 months)
           3 = Loyal     (49+ months)

    2. charges_per_month (float)
       TotalCharges / (tenure + 1) estimates the average monthly spend
       adjusted for new customers. A sudden spike may indicate upselling
       or billing errors that drive churn.

    3. service_count (int 0–8)
       Count of active add-on services per customer. Customers with more
       services are more embedded in the ecosystem (higher switching cost)
       and statistically churn less. This is a loyalty/stickiness proxy.

    Args:
        df: Cleaned DataFrame from clean_data().

    Returns:
        pd.DataFrame: DataFrame with 3 additional engineered columns.
    """
    print_section('STEP 3 — FEATURE ENGINEERING')

    # ── 3a. Tenure group (ordinal) ────────────────────────────────────────────
    bins   = [0, 12, 24, 48, df['tenure'].max() + 1]
    labels = [0, 1, 2, 3]   # ordinal encoding: preserves lifecycle ordering
    df['tenure_group'] = pd.cut(
        df['tenure'], bins=bins, labels=labels, right=True, include_lowest=True
    ).astype(int)
    print(f'  ✔  tenure_group   : distribution = {df["tenure_group"].value_counts().sort_index().to_dict()}')

    # ── 3b. Charges per month ─────────────────────────────────────────────────
    # Add 1 to denominator to avoid division by zero for tenure=0 customers
    df['charges_per_month'] = (df['TotalCharges'] / (df['tenure'] + 1)).round(2)
    print(f'  ✔  charges_per_month : mean=${df["charges_per_month"].mean():.2f}, '
          f'max=${df["charges_per_month"].max():.2f}')

    # ── 3c. Service count ─────────────────────────────────────────────────────
    # These are the binary add-on service columns (already 0/1 after encoding)
    service_cols = [
        'PhoneService', 'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    # Temporarily encode Yes→1/No→0 for summation (full encoding happens next step)
    temp = df[service_cols].replace({'Yes': 1, 'No': 0, 'No phone service': 0,
                                     'No internet service': 0})
    df['service_count'] = temp.sum(axis=1).astype(int)
    print(f'  ✔  service_count  : range {df["service_count"].min()}–{df["service_count"].max()}, '
          f'mean={df["service_count"].mean():.2f}')

    print(f'\n  New features added: tenure_group, charges_per_month, service_count')
    print(f'  New shape: {df.shape[0]:,} rows × {df.shape[1]} columns')
    return df


# =============================================================================
# STEP 4 — ENCODE BINARY YES/NO COLUMNS
# =============================================================================

def encode_binary_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map all binary Yes/No string columns to integer 1/0.

    Several columns contain three-value strings like:
        'Yes', 'No', 'No internet service'
        'Yes', 'No', 'No phone service'
    We treat the third value as equivalent to 'No' (0) — the customer
    does not have that service, so it maps logically to 0.

    Why separate from LabelEncoder?
    ────────────────────────────────
    Binary columns mapped to 0/1 are immediately interpretable and
    semantically meaningful. LabelEncoder on a binary column would do
    the same thing but with arbitrary ordering — using map() makes the
    intent explicit and deterministic.

    Args:
        df: DataFrame after feature engineering.

    Returns:
        pd.DataFrame: DataFrame with all binary string columns replaced by int.
    """
    print_section('STEP 4 — ENCODE BINARY YES/NO COLUMNS')

    # Mapping covers all three-value variants found in this dataset
    binary_map = {
        'Yes': 1, 'No': 0,
        'No internet service': 0,
        'No phone service': 0,
        1: 1, 0: 0    # pass-through for already-encoded columns
    }

    encoded_cols = []
    for col in df.select_dtypes(include='object').columns:
        unique_vals = set(df[col].unique())
        # Column qualifies if all its values are in our binary map
        if unique_vals <= set(binary_map.keys()):
            df[col] = df[col].map(binary_map).astype(int)
            encoded_cols.append(col)

    print(f'  ✔  Binary-encoded {len(encoded_cols)} columns:')
    for col in encoded_cols:
        print(f'       {col}')

    remaining_str = df.select_dtypes(include='object').columns.tolist()
    print(f'\n  Remaining string columns (multi-class): {remaining_str}')
    return df


# =============================================================================
# STEP 5 — LABEL ENCODE MULTI-CLASS CATEGORICALS
# =============================================================================

def label_encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Apply sklearn LabelEncoder to all remaining multi-class string columns.

    Each encoder is saved to a dictionary keyed by column name.
    This dictionary is later serialised to label_encoders.pkl so the
    Streamlit app can apply the exact same integer mapping during inference.

    ⚠ Training/serving symmetry:
    ─────────────────────────────
    If a new category appears at inference time that was not seen during
    training, LabelEncoder will raise ValueError. The Streamlit app handles
    this with a try/except that falls back to -1. For production systems,
    consider OrdinalEncoder with handle_unknown='use_encoded_value'.

    Args:
        df: DataFrame with only multi-class object columns remaining.

    Returns:
        Tuple of:
            pd.DataFrame : fully numeric DataFrame
            dict         : {column_name: fitted LabelEncoder}
    """
    print_section('STEP 5 — LABEL ENCODE MULTI-CLASS CATEGORICALS')

    label_encoders = {}
    multi_class_cols = df.select_dtypes(include='object').columns.tolist()

    if not multi_class_cols:
        print('  ℹ  No multi-class string columns found — skipping.')
        return df, label_encoders

    for col in multi_class_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        print(f'  ✔  {col:<25} → {mapping}')

    remaining = df.select_dtypes(include='object').shape[1]
    print(f'\n  Object columns remaining after encoding: {remaining}')
    print(f'  Final dataset shape: {df.shape[0]:,} rows × {df.shape[1]} columns')
    return df, label_encoders


# =============================================================================
# STEP 6 — TRAIN / TEST SPLIT
# =============================================================================

def split_data(df: pd.DataFrame) -> tuple:
    """
    Split the fully encoded DataFrame into train and test sets.

    Stratification:
    ───────────────
    We use stratify=y to ensure both train and test sets preserve the
    original class ratio (~26% churn). Without stratification, a random
    split could accidentally put all churners in one set, leading to
    overfit evaluation metrics.

    SMOTE note:
    ───────────
    SMOTE is applied AFTER splitting, ONLY to the training set.
    Applying SMOTE before splitting would cause data leakage — synthetic
    samples generated from test-set examples would contaminate training,
    producing artificially inflated evaluation scores.

    Args:
        df: Fully encoded and feature-engineered DataFrame.

    Returns:
        Tuple: (X_train, X_test, y_train, y_test, feature_names)
    """
    print_section('STEP 6 — TRAIN / TEST SPLIT')

    X = df.drop(columns=['Churn'])
    y = df['Churn']

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y           # preserve churn ratio in both sets
    )

    print(f'  ✔  Train set : {X_train.shape[0]:,} rows  '
          f'(churn rate: {y_train.mean():.2%})')
    print(f'  ✔  Test  set : {X_test.shape[0]:,} rows  '
          f'(churn rate: {y_test.mean():.2%})')
    print(f'  ✔  Features  : {len(feature_names)}')
    print(f'  ✔  Feature list: {feature_names}')

    return X_train, X_test, y_train, y_test, feature_names


# =============================================================================
# STEP 7 — STANDARD SCALING
# =============================================================================

def scale_features(
    X_train: pd.DataFrame,
    X_test:  pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit StandardScaler on training data and transform both train and test.

    Why scale?
    ──────────
    Logistic Regression is sensitive to feature magnitude — an unscaled
    'tenure' (0–72) would dominate 'SeniorCitizen' (0–1) purely due to
    scale, not predictive power. Scaling makes the gradient descent
    converge faster and the coefficients comparable.

    Random Forest does NOT require scaling (it's a tree-based model and
    uses split thresholds, not distances). However, we scale the input
    for RF as well to keep a single unified preprocessing pipeline —
    simplifying the Streamlit inference code significantly.

    ⚠  CRITICAL — Fit on train, transform both:
    ─────────────────────────────────────────────
    We fit the scaler ONLY on X_train, then transform both X_train and
    X_test with those train-set statistics. Fitting on X_test (or the
    full dataset) would cause data leakage — the model would indirectly
    "see" test-set statistics during training.

    Args:
        X_train: Training feature matrix (DataFrame).
        X_test:  Test feature matrix (DataFrame).

    Returns:
        Tuple of:
            np.ndarray     : X_train_scaled
            np.ndarray     : X_test_scaled
            StandardScaler : fitted scaler (to be serialised)
    """
    print_section('STEP 7 — FEATURE SCALING (StandardScaler)')

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)   # fit + transform train
    X_test_scaled  = scaler.transform(X_test)         # transform only — no fit

    print(f'  ✔  Scaler fitted on training set ({X_train.shape[0]:,} samples)')
    print(f'  ✔  Train features: mean ≈ 0, std ≈ 1 (post-scale)')
    print(f'  ✔  Scaling statistics (first 5 features):')
    for i, col in enumerate(X_train.columns[:5]):
        print(f'       {col:<25} mean={scaler.mean_[i]:>8.4f}  std={scaler.scale_[i]:>8.4f}')

    return X_train_scaled, X_test_scaled, scaler


# =============================================================================
# STEP 8 — SMOTE (Synthetic Minority Oversampling Technique)
# =============================================================================

def apply_smote(
    X_train_scaled: np.ndarray,
    y_train:        pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """
    Balance the training set by synthesising new minority-class samples.

    The Problem:
    ────────────
    The dataset has ~26% churners vs ~74% non-churners. A naive model
    could achieve 74% accuracy by always predicting 'No Churn' — yet it
    would be completely useless for business purposes (it identifies 0%
    of actual churners). We call this the accuracy paradox.

    SMOTE's Solution:
    ─────────────────
    SMOTE creates *synthetic* churn samples (not duplicates) by:
    1. Selecting a minority sample (a real churner)
    2. Finding its k nearest neighbours in feature space
    3. Interpolating a new synthetic sample somewhere along the line
       connecting the real sample to one of its neighbours

    Result: a balanced 50/50 training set that forces the model to learn
    equally from both classes.

    Why only on train set:
    ──────────────────────
    We evaluate on the original test set (real distribution) to measure
    how the model performs in the real world, not on synthetic data.
    Applying SMOTE before the split would leak synthetic test data into
    training and give falsely optimistic evaluation scores.

    Args:
        X_train_scaled: Scaled training features (np.ndarray).
        y_train:        Training labels (pd.Series).

    Returns:
        Tuple of:
            np.ndarray : X_train_resampled (larger, balanced)
            np.ndarray : y_train_resampled (balanced labels)
    """
    print_section('STEP 8 — SMOTE OVERSAMPLING')

    before_counts = pd.Series(y_train).value_counts().sort_index()
    print(f'  Before SMOTE — Class 0 (retained): {before_counts[0]:,}  '
          f'| Class 1 (churned): {before_counts[1]:,}')
    print(f'  Imbalance ratio: {before_counts[0]/before_counts[1]:.2f}:1')

    smote = SMOTE(
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=RANDOM_STATE
    )
    X_resampled, y_resampled = smote.fit_resample(X_train_scaled, y_train)

    after_counts = pd.Series(y_resampled).value_counts().sort_index()
    print(f'\n  After  SMOTE — Class 0 (retained): {after_counts[0]:,}  '
          f'| Class 1 (churned): {after_counts[1]:,}')
    print(f'  New training set size: {len(y_resampled):,} samples (was {len(y_train):,})')
    print(f'  Synthetic samples added: {len(y_resampled) - len(y_train):,}')

    return X_resampled, y_resampled


# =============================================================================
# STEP 9 — TRAIN LOGISTIC REGRESSION (BASELINE)
# =============================================================================

def train_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray
) -> LogisticRegression:
    """
    Train a Logistic Regression classifier as the baseline model.

    Role in the Pipeline:
    ─────────────────────
    Logistic Regression is a linear probabilistic model. It assumes a
    linear decision boundary between classes, making it:
    - Fast to train (seconds even on large datasets)
    - Highly interpretable (coefficients = feature weights)
    - A strong baseline that tree models should beat

    If Random Forest only marginally outperforms Logistic Regression,
    that suggests the problem is approximately linear and a simpler model
    may be sufficient for production.

    Key Hyperparameters:
    ─────────────────────
    C=1.0      : Inverse regularisation strength. Higher C → less
                 regularisation → more complex model → risk of overfit.
    max_iter   : LR uses gradient descent; 1000 iterations ensures it
                 converges on this scaled, SMOTE-balanced dataset.
    solver     : 'lbfgs' is the default and works well for binary classification.

    Args:
        X_train: SMOTE-balanced scaled training features.
        y_train: SMOTE-balanced training labels.

    Returns:
        LogisticRegression: Fitted model.
    """
    print_section('STEP 9 — TRAIN LOGISTIC REGRESSION (BASELINE)')

    lr = LogisticRegression(
        C=LR_C,
        max_iter=LR_MAX_ITER,
        random_state=RANDOM_STATE,
        class_weight='balanced',   # extra safety weight even after SMOTE
        solver='lbfgs',
        n_jobs=-1
    )

    t_start = time.time()
    lr.fit(X_train, y_train)
    elapsed = time.time() - t_start

    print(f'  ✔  Logistic Regression trained in {elapsed:.2f}s')
    print(f'  ✔  Iterations to convergence: {lr.n_iter_[0]}')
    return lr


# =============================================================================
# STEP 10 — TRAIN RANDOM FOREST (PRIMARY MODEL)
# =============================================================================

def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier — the primary production model.

    Why Random Forest?
    ──────────────────
    Random Forest is an ensemble of decision trees. Each tree is trained
    on a bootstrap sample (random subset of rows) and at each split only
    considers a random subset of features. The final prediction is the
    majority vote across all trees.

    Advantages for this problem:
    ─────────────────────────────
    • Handles non-linear relationships (e.g., MonthlyCharges vs Churn)
    • Robust to outliers (uses rank-based splits, not raw values)
    • Built-in feature importance (via mean decrease in impurity)
    • Does not require feature scaling (though we scale for pipeline unity)
    • Performs well on mixed numerical/categorical data
    • Less prone to overfitting than a single decision tree

    Key Hyperparameters:
    ─────────────────────
    n_estimators=200     : 200 trees — good accuracy/speed trade-off.
                           Results stabilise around 100–150 trees; 200
                           gives a small extra boost in stability.
    max_depth=15         : Limits tree depth to prevent overfitting.
                           Each tree can still model complex patterns.
    min_samples_split=5  : A node needs at least 5 samples to split.
                           Prevents very specific, overfit leaf nodes.
    min_samples_leaf=2   : Each leaf must have at least 2 samples.
                           Guards against memorising individual points.
    class_weight=        : Applies inverse-class-frequency weights on
    'balanced'             top of SMOTE — double protection against
                           the original imbalance affecting the ensemble.
    n_jobs=-1            : Use all available CPU cores in parallel.

    Args:
        X_train: SMOTE-balanced scaled training features.
        y_train: SMOTE-balanced training labels.

    Returns:
        RandomForestClassifier: Fitted model (saved as primary artefact).
    """
    print_section('STEP 10 — TRAIN RANDOM FOREST (PRIMARY MODEL)')

    rf = RandomForestClassifier(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_split=RF_MIN_SAMPLES_SPLIT,
        min_samples_leaf=RF_MIN_SAMPLES_LEAF,
        class_weight='balanced',
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0
    )

    t_start = time.time()
    rf.fit(X_train, y_train)
    elapsed = time.time() - t_start

    print(f'  ✔  Random Forest trained in {elapsed:.2f}s')
    print(f'  ✔  Trees: {rf.n_estimators}  |  Max depth: {rf.max_depth}')
    print(f'  ✔  Features per split: {rf.max_features}')
    return rf


# =============================================================================
# STEP 11 — EVALUATE MODELS
# =============================================================================

def evaluate_model(
    model,
    X_test:  np.ndarray,
    y_test:  pd.Series,
    model_name: str
) -> dict:
    """
    Generate a comprehensive evaluation report for a trained model.

    Metrics Explained:
    ──────────────────
    Accuracy
        (TP + TN) / total — overall correct predictions.
        ⚠ Can be misleading with imbalanced classes.

    Precision (for class 1 = Churn)
        TP / (TP + FP) — of customers flagged as likely to churn,
        what fraction actually did? High precision = fewer false alarms,
        meaning fewer unnecessary retention offers sent to loyal customers.

    Recall (Sensitivity) (for class 1 = Churn)
        TP / (TP + FN) — of all customers who actually churned, what
        fraction did we catch? High recall = we miss fewer churners.
        This is the metric businesses usually prioritise: the cost of a
        missed churner (lost revenue) exceeds the cost of a false alarm
        (wasted retention offer).

    F1-Score
        Harmonic mean of Precision and Recall. Best single metric when
        both false positives and false negatives matter.

    ROC-AUC
        Area under the Receiver Operating Characteristic curve.
        Measures the model's ability to rank churners above non-churners
        across all possible thresholds. 0.5 = random, 1.0 = perfect.
        AUC is threshold-independent and the most reliable metric for
        imbalanced binary classification.

    Args:
        model      : Fitted sklearn estimator.
        X_test     : Scaled test features.
        y_test     : True test labels.
        model_name : Display name for console output.

    Returns:
        dict: {accuracy, auc, y_pred, y_prob}
    """
    print_section(f'STEP 11 — EVALUATE: {model_name}')

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]   # probability of class 1 (churn)

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    print(f'\n  {"─"*50}')
    print(f'  Model        : {model_name}')
    print(f'  Accuracy     : {acc:.4f}  ({acc*100:.2f}%)')
    print(f'  ROC-AUC      : {auc:.4f}  ({auc*100:.2f}%)')
    print(f'  {"─"*50}')
    print(f'\n  Classification Report:')
    print(classification_report(
        y_test, y_pred,
        target_names=['Retained (0)', 'Churned (1)'],
        digits=4
    ))

    return {
        'accuracy': acc,
        'auc'     : auc,
        'y_pred'  : y_pred,
        'y_prob'  : y_prob,
    }


# =============================================================================
# STEP 12 — VISUALISE RESULTS
# =============================================================================

def plot_confusion_matrices(
    y_test:    pd.Series,
    lr_results: dict,
    rf_results: dict
) -> None:
    """
    Plot side-by-side confusion matrices for both models.

    The confusion matrix shows four quadrants:
    ────────────────────────────────────────────
    True Negative  (TN) — correctly predicted non-churn
    False Positive (FP) — non-churn predicted as churn (false alarm)
    False Negative (FN) — churn missed entirely (most costly error)
    True Positive  (TP) — correctly predicted churn

    For churn prediction, False Negatives are the most expensive error
    (we lose a customer we could have retained). False Positives are a
    smaller cost (we spent a retention budget on a loyal customer).

    Args:
        y_test     : True test labels.
        lr_results : dict from evaluate_model() for Logistic Regression.
        rf_results : dict from evaluate_model() for Random Forest.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Confusion Matrices — Model Comparison', fontsize=15, fontweight='bold')

    for ax, results, title in zip(
        axes,
        [lr_results, rf_results],
        ['Logistic Regression (Baseline)', 'Random Forest (Primary)']
    ):
        cm = confusion_matrix(y_test, results['y_pred'])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=['Retained', 'Churned'])
        disp.plot(ax=ax, colorbar=False, cmap='Blues')
        ax.set_title(f'{title}\nAcc: {results["accuracy"]:.3f}  |  AUC: {results["auc"]:.3f}',
                     fontsize=11)

        # Annotate each cell with rate
        total = cm.sum()
        for i in range(2):
            for j in range(2):
                ax.text(j, i + 0.3,
                        f'({cm[i,j]/total*100:.1f}%)',
                        ha='center', va='center',
                        fontsize=9, color='grey')

    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, 'confusion_matrices.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  💾  Saved: {path}')


def plot_feature_importance(
    rf_model:      RandomForestClassifier,
    feature_names: list,
    top_n:         int = 15
) -> None:
    """
    Plot the top-N most important features from the Random Forest.

    Feature importance in Random Forest is measured by 'Mean Decrease in
    Impurity' (MDI) — also called Gini importance. It measures how much
    each feature reduces the weighted impurity (uncertainty) across all
    splits in all trees.

    Higher importance = the feature is used more often and produces
    cleaner splits → it carries more predictive signal for churn.

    This chart is used in the Streamlit app's Analytics page and also
    guides future feature engineering decisions.

    Args:
        rf_model      : Fitted RandomForestClassifier.
        feature_names : List of feature column names.
        top_n         : Number of top features to display (default 15).
    """
    importances = rf_model.feature_importances_
    fi_df = pd.DataFrame({
        'Feature'   : feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))

    palette = sns.color_palette('YlOrRd_r', len(fi_df))
    bars = ax.barh(fi_df['Feature'][::-1], fi_df['Importance'][::-1],
                   color=palette[::-1], edgecolor='white', linewidth=0.8)

    ax.set_title(f'Top {top_n} Feature Importances — Random Forest',
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Mean Decrease in Impurity (Gini Importance)')
    ax.set_xlim(0, fi_df['Importance'].max() * 1.15)

    for bar, val in zip(bars, fi_df['Importance'][::-1]):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f'{val:.4f}', va='center', fontsize=9)

    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, 'feature_importance.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  💾  Saved: {path}')

    print(f'\n  Top 10 features by importance:')
    for _, row in fi_df.head(10).iterrows():
        bar_len = int(row['Importance'] * 400)
        print(f'    {row["Feature"]:<25} {row["Importance"]:.4f}  {"█" * bar_len}')


def plot_roc_curves(
    y_test:     pd.Series,
    lr_results: dict,
    rf_results: dict
) -> None:
    """
    Plot ROC curves for both models on the same axes for comparison.

    The ROC curve plots True Positive Rate (Recall) against False Positive
    Rate at every possible classification threshold. The area under this
    curve (AUC) summarises performance in a single number:
        AUC = 0.5  →  no better than random guessing
        AUC = 1.0  →  perfect classifier

    A model shifted toward the top-left corner has both high recall and
    low false alarm rate — the ideal operating region.

    Args:
        y_test     : True test labels.
        lr_results : dict from evaluate_model() for Logistic Regression.
        rf_results : dict from evaluate_model() for Random Forest.
    """
    from sklearn.metrics import roc_curve

    fig, ax = plt.subplots(figsize=(9, 7))

    for results, label, color in [
        (lr_results, 'Logistic Regression', '#6C63FF'),
        (rf_results, 'Random Forest',       '#FF4B4B'),
    ]:
        fpr, tpr, _ = roc_curve(y_test, results['y_prob'])
        ax.plot(fpr, tpr,
                label=f'{label}  (AUC = {results["auc"]:.4f})',
                color=color, linewidth=2.5)

    ax.plot([0, 1], [0, 1], 'w--', linewidth=1.5, label='Random Chance (AUC = 0.50)')
    ax.fill_between([0, 1], [0, 1], alpha=0.05, color='white')

    ax.set_title('ROC Curves — Model Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('False Positive Rate (1 - Specificity)')
    ax.set_ylabel('True Positive Rate (Recall / Sensitivity)')
    ax.legend(loc='lower right', fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])

    plt.tight_layout()
    path = os.path.join(IMAGES_DIR, 'roc_curves.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  💾  Saved: {path}')


# =============================================================================
# STEP 13 — SERIALISE ARTEFACTS
# =============================================================================

def save_artefacts(
    model:          RandomForestClassifier,
    scaler:         StandardScaler,
    label_encoders: dict
) -> None:
    """
    Serialise trained model, scaler, and encoders to disk using joblib.

    Why joblib over pickle?
    ────────────────────────
    joblib is the recommended serialisation library for NumPy arrays and
    sklearn objects because:
    • It uses memory-mapped file I/O — much faster for large arrays
    • It compresses NumPy arrays efficiently (significant for forests
      with 200 trees, each containing hundreds of nodes)
    • It is used internally by sklearn itself

    What is saved:
    ──────────────
    churn_model.pkl
        The fitted RandomForestClassifier. Contains all 200 trained
        decision trees and their split rules. ~5–15MB.

    scaler.pkl
        The fitted StandardScaler. Contains mean_ and scale_ arrays
        (one value per feature). Used to scale inference inputs
        with the SAME statistics as training — prevents skew.

    label_encoders.pkl
        Dict of {column_name: LabelEncoder}. Each encoder stores the
        classes_ array so we can map new string inputs to the correct
        integers at inference time.

    Args:
        model          : Fitted RandomForestClassifier.
        scaler         : Fitted StandardScaler.
        label_encoders : Dict of fitted LabelEncoders.
    """
    print_section('STEP 13 — SERIALISE ARTEFACTS WITH JOBLIB')

    artefacts = {
        MODEL_PATH   : model,
        SCALER_PATH  : scaler,
        ENCODERS_PATH: label_encoders,
    }

    for path, obj in artefacts.items():
        joblib.dump(obj, path, compress=3)   # compress=3 → good size/speed trade-off
        size_kb = os.path.getsize(path) / 1024
        print(f'  ✔  Saved: {path:<45} ({size_kb:,.1f} KB)')

    # Verify round-trip — load each artefact back and confirm it's usable
    print('\n  Verifying artefacts (round-trip load):')
    loaded_model   = joblib.load(MODEL_PATH)
    loaded_scaler  = joblib.load(SCALER_PATH)
    loaded_encoders= joblib.load(ENCODERS_PATH)

    print(f'  ✔  Model    : {type(loaded_model).__name__} '
          f'— {loaded_model.n_estimators} trees')
    print(f'  ✔  Scaler   : {type(loaded_scaler).__name__} '
          f'— {len(loaded_scaler.mean_)} features')
    print(f'  ✔  Encoders : {len(loaded_encoders)} column encoders '
          f'— {list(loaded_encoders.keys())}')


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main() -> None:
    """
    Orchestrate the full training pipeline from raw CSV to saved artefacts.

    Execution order:
        ensure_dirs → load → clean → engineer → encode binary →
        label encode → split → scale → SMOTE →
        train LR → train RF → evaluate both →
        plot results → save artefacts → print summary
    """
    pipeline_start = time.time()

    print('\n' + '█' * 70)
    print('  TELECOM CUSTOMER CHURN — ML TRAINING PIPELINE')
    print('  Customer-Churn-Prediction / train_model.py')
    print('█' * 70)

    # ── Infrastructure ────────────────────────────────────────────────────────
    ensure_dirs()

    # ── Data pipeline ─────────────────────────────────────────────────────────
    df = load_data(DATA_PATH)
    df = clean_data(df)
    df = engineer_features(df)
    df = encode_binary_columns(df)
    df, label_encoders = label_encode_categoricals(df)

    # ── ML pipeline ───────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test, feature_names = split_data(df)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    X_train_resampled, y_train_resampled  = apply_smote(X_train_scaled, y_train)

    # ── Training ──────────────────────────────────────────────────────────────
    lr_model = train_logistic_regression(X_train_resampled, y_train_resampled)
    rf_model = train_random_forest(X_train_resampled, y_train_resampled)

    # ── Evaluation ────────────────────────────────────────────────────────────
    print_section('STEP 11 — MODEL EVALUATION')
    lr_results = evaluate_model(lr_model, X_test_scaled, y_test, 'Logistic Regression')
    rf_results = evaluate_model(rf_model, X_test_scaled, y_test, 'Random Forest')

    # ── Visualisations ────────────────────────────────────────────────────────
    print_section('STEP 12 — GENERATE & SAVE VISUALISATIONS')
    plot_confusion_matrices(y_test, lr_results, rf_results)
    plot_feature_importance(rf_model, feature_names)
    plot_roc_curves(y_test, lr_results, rf_results)

    # ── Serialise ─────────────────────────────────────────────────────────────
    # Save Random Forest as the primary production model
    save_artefacts(rf_model, scaler, label_encoders)

    # ── Final Summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - pipeline_start
    print('\n' + '█' * 70)
    print('  TRAINING PIPELINE COMPLETE')
    print('█' * 70)
    print(f'\n  {"Metric":<30} {"Logistic Regression":>22} {"Random Forest":>16}')
    print(f'  {"─"*68}')
    print(f'  {"Accuracy":<30} {lr_results["accuracy"]*100:>21.2f}%'
          f' {rf_results["accuracy"]*100:>15.2f}%')
    print(f'  {"ROC-AUC":<30} {lr_results["auc"]*100:>21.2f}%'
          f' {rf_results["auc"]*100:>15.2f}%')
    print(f'\n  Primary model saved : {MODEL_PATH}')
    print(f'  Scaler saved        : {SCALER_PATH}')
    print(f'  Encoders saved      : {ENCODERS_PATH}')
    print(f'\n  Images saved to     : {IMAGES_DIR}/')
    print(f'  Total runtime       : {elapsed:.1f}s')
    print(f'\n  ✅  Run  →  streamlit run app/streamlit_app.py  to launch the app.\n')


# =============================================================================
# SCRIPT ENTRY GUARD
# =============================================================================

if __name__ == '__main__':
    # This guard ensures main() only runs when the script is executed directly:
    #   python train_model.py         ← runs
    #   import train_model            ← does NOT run (safe for testing/imports)
    main()
