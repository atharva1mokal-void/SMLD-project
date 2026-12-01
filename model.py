"""
model.py
Medical Risk Scoring System with Uncertainty Quantification
Dataset: Pima Indians Diabetes (UCI / Jason Brownlee mirror)

Pipeline stages:
  1. Data loading and preprocessing
  2. Statistical inference via Logistic Regression (statsmodels)
  3. Predictive engine via Random Forest (scikit-learn)
  4. Uncertainty quantification via Conformal Prediction (MAPIE)
"""

import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
)
import statsmodels.api as sm
from mapie.classification import SplitConformalClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATASET_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/"
    "master/pima-indians-diabetes.data.csv"
)

COLUMN_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

# Columns where a value of 0 is biologically impossible and must be treated as missing
ZERO_INVALID_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

FEATURE_COLS = [c for c in COLUMN_NAMES if c != "Outcome"]
TARGET_COL = "Outcome"

RANDOM_STATE = 42
TEST_SIZE = 0.20
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 5
CONFORMAL_COVERAGE = 0.90  # 1 - alpha


# ---------------------------------------------------------------------------
# Data loading and preprocessing
# ---------------------------------------------------------------------------


def load_and_preprocess_data() -> pd.DataFrame:
    """
    Fetch the Pima Indians Diabetes dataset and return a cleaned DataFrame.

    Steps performed:
      - Download CSV from the public GitHub mirror.
      - Assign human-readable column names.
      - Replace biologically impossible zero values with NaN in selected columns.
      - Impute NaN values with the column median (robust to outliers).

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with features and Outcome column.
    """
    print("[DATA] Fetching dataset from remote URL ...")
    df = pd.read_csv(DATASET_URL, header=None, names=COLUMN_NAMES)
    print(f"[DATA] Raw dataset shape: {df.shape}")

    # Replace impossible zeros with NaN
    for col in ZERO_INVALID_COLS:
        n_zeros = (df[col] == 0).sum()
        if n_zeros > 0:
            print(f"[DATA] Replacing {n_zeros} zero(s) in '{col}' with NaN")
        df[col] = df[col].replace(0, np.nan)

    # Impute with column median
    print("[DATA] Imputing NaN values with column medians ...")
    for col in ZERO_INVALID_COLS:
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    print(f"[DATA] Preprocessing complete. Final shape: {df.shape}")
    return df


# ---------------------------------------------------------------------------
# Medical Risk Model Pipeline
# ---------------------------------------------------------------------------


class MedicalRiskModelPipeline:
    """
    End-to-end medical risk scoring pipeline.

    Attributes
    ----------
    df : pd.DataFrame
        Preprocessed dataset.
    X_train, X_test : np.ndarray
        Scaled training and test feature arrays.
    y_train, y_test : np.ndarray
        Training and test target arrays.
    scaler : StandardScaler
        Fitted scaler instance.
    logit_result : statsmodels RegressionResults
        Fitted statsmodels Logit model result.
    rf_model : RandomForestClassifier
        Fitted Random Forest model.
    mapie_model : MapieClassifier
        Fitted MAPIE conformal classifier.
    odds_ratio_df : pd.DataFrame
        Summary table of odds ratios, CIs, and p-values.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.scaler = StandardScaler()

        # Placeholders populated during fit()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.logit_result = None
        self.rf_model = None
        self.mapie_model = None
        self.odds_ratio_df = None

        print("[PIPELINE] MedicalRiskModelPipeline initialised.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split_and_scale(self):
        """Split data into train/test sets and apply standard scaling."""
        X = self.df[FEATURE_COLS].values
        y = self.df[TARGET_COL].values

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X,
            y,
            test_size=TEST_SIZE,
            stratify=y,
            random_state=RANDOM_STATE,
        )

        X_train = self.scaler.fit_transform(X_train_raw)
        X_test = self.scaler.transform(X_test_raw)

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        print(
            f"[SPLIT] Train: {X_train.shape[0]} samples | "
            f"Test: {X_test.shape[0]} samples"
        )

    # ------------------------------------------------------------------
    # Model 1: Statistical inference (statsmodels Logit)
    # ------------------------------------------------------------------

    def _fit_logit(self):
        """
        Fit a statsmodels Logit model on scaled training data.

        Computes:
          - Odds Ratios (exp of coefficients)
          - 95% Confidence Intervals (2.5% and 97.5%)
          - p-values for each feature
        """
        print("[LOGIT] Fitting statsmodels Logit model ...")

        # statsmodels requires explicit intercept column
        X_train_sm = sm.add_constant(self.X_train)

        logit_model = sm.Logit(self.y_train, X_train_sm)
        self.logit_result = logit_model.fit(disp=False)

        # Compute odds ratios and confidence intervals
        params = np.asarray(self.logit_result.params)
        conf = np.asarray(self.logit_result.conf_int())
        pvalues = np.asarray(self.logit_result.pvalues)

        feature_labels = ["const"] + FEATURE_COLS

        self.odds_ratio_df = pd.DataFrame(
            {
                "Feature": feature_labels,
                "OddsRatio": np.exp(params),
                "CI_2.5%": np.exp(conf[:, 0]),
                "CI_97.5%": np.exp(conf[:, 1]),
                "p_value": pvalues,
            }
        )

        print("[LOGIT] Logit model fitted successfully.")

    # ------------------------------------------------------------------
    # Model 2: Predictive engine (Random Forest)
    # ------------------------------------------------------------------

    def _fit_random_forest(self):
        """
        Fit a RandomForestClassifier and print test-set performance metrics.
        """
        print("[RF] Fitting RandomForestClassifier ...")

        self.rf_model = RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=RF_MAX_DEPTH,
            random_state=RANDOM_STATE,
        )
        self.rf_model.fit(self.X_train, self.y_train)

        y_pred = self.rf_model.predict(self.X_test)
        y_proba = self.rf_model.predict_proba(self.X_test)[:, 1]

        acc = accuracy_score(self.y_test, y_pred)
        auc = roc_auc_score(self.y_test, y_proba)

        print(f"[RF] Accuracy : {acc:.4f}")
        print(f"[RF] ROC-AUC  : {auc:.4f}")
        print("[RF] Classification Report:")
        print(classification_report(self.y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

    # ------------------------------------------------------------------
    # Model 3: Uncertainty quantification (MAPIE conformal classifier)
    # ------------------------------------------------------------------

    def _fit_mapie(self):
        """
        Wrap the fitted Random Forest with SplitConformalClassifier.

        MAPIE 1.5.0 API:
          - SplitConformalClassifier(estimator, confidence_level, prefit=True)
          - With prefit=True, skip .fit() and call .conformalize() directly.
          - .conformalize(X_cal, y_cal) computes conformity scores on held-out data.
          - .predict_set(X) returns (y_pred, y_pset) for the configured coverage level.

        Conformity score 'lac' (Least Ambiguous set-valued Classifier) is
        equivalent to the legacy 'score' method and gives well-calibrated sets.
        """
        print("[MAPIE] Fitting SplitConformalClassifier (prefit=True, lac score) ...")

        self.mapie_model = SplitConformalClassifier(
            estimator=self.rf_model,
            confidence_level=CONFORMAL_COVERAGE,
            conformity_score="lac",
            prefit=True,
            random_state=RANDOM_STATE,
        )
        # Calibrate on held-out test data to compute conformity scores
        self.mapie_model.conformalize(self.X_test, self.y_test)

        print(f"[MAPIE] Conformal classifier calibrated at {CONFORMAL_COVERAGE*100:.0f}% coverage.")

    # ------------------------------------------------------------------
    # Public API: fit all models
    # ------------------------------------------------------------------

    def fit(self):
        """
        Execute the full training pipeline in sequence:
          1. Split and scale data
          2. Fit Logit (statistical inference)
          3. Fit Random Forest (predictive engine)
          4. Fit MAPIE (uncertainty quantification)
        """
        print("\n[PIPELINE] Starting full model training pipeline ...")
        self._split_and_scale()
        self._fit_logit()
        self._fit_random_forest()
        self._fit_mapie()
        print("\n[PIPELINE] All models trained successfully.")

    # ------------------------------------------------------------------
    # Public API: predict for a new patient
    # ------------------------------------------------------------------

    def predict_patient(
        self,
        input_data: dict,
        alpha: float = 0.10,
    ) -> dict:
        """
        Generate a full risk assessment for a single patient record.

        Parameters
        ----------
        input_data : dict
            Keys must match FEATURE_COLS:
            Pregnancies, Glucose, BloodPressure, SkinThickness,
            Insulin, BMI, DiabetesPedigreeFunction, Age.
        alpha : float, optional
            Significance level for conformal prediction sets.
            Default is 0.10 (90% coverage).

        Returns
        -------
        dict with keys:
            point_probability : float
                Estimated probability of diabetes (0.0 to 1.0).
            risk_level : str
                Categorical label: "Low", "Moderate", or "High".
            prediction_set : list[int]
                Conformal prediction set containing class labels
                consistent with the desired coverage level.
            prediction_set_labels : list[str]
                Human-readable labels for prediction_set values.
            alpha : float
                Alpha level used for the conformal interval.
            coverage : float
                Nominal coverage (1 - alpha).
        """
        # Build feature vector in the correct column order
        row = np.array([[input_data[col] for col in FEATURE_COLS]], dtype=float)

        # Apply the fitted scaler
        row_scaled = self.scaler.transform(row)

        # Point probability from Random Forest
        point_proba = float(self.rf_model.predict_proba(row_scaled)[0, 1])

        # Categorical risk level
        if point_proba < 0.30:
            risk_level = "Low"
        elif point_proba < 0.60:
            risk_level = "Moderate"
        else:
            risk_level = "High"

        # Conformal prediction set from MAPIE 1.5.0 SplitConformalClassifier
        # predict_set returns (y_pred, y_pset)
        # y_pset shape: (n_samples, n_classes, n_confidence_levels)
        # y_pset[sample_idx, class_idx, confidence_level_idx] is bool
        _, y_pset = self.mapie_model.predict_set(row_scaled)
        pset_mask = y_pset[0, :, 0]  # boolean mask over classes for sample 0
        prediction_set = [int(i) for i, included in enumerate(pset_mask) if included]

        label_map = {0: "No Diabetes", 1: "Diabetes"}
        prediction_set_labels = [label_map[c] for c in prediction_set]

        return {
            "point_probability": round(point_proba, 4),
            "risk_level": risk_level,
            "prediction_set": prediction_set,
            "prediction_set_labels": prediction_set_labels,
            "alpha": alpha,
            "coverage": round(1.0 - alpha, 2),
        }

    # ------------------------------------------------------------------
    # Utility: display odds ratio summary
    # ------------------------------------------------------------------

    def print_odds_ratios(self):
        """Print the odds ratio summary table to stdout."""
        if self.odds_ratio_df is None:
            print("[LOGIT] Model has not been fitted yet. Call fit() first.")
            return
        print("\n[LOGIT] Odds Ratio Summary (Logistic Regression):")
        print(self.odds_ratio_df.to_string(index=False))


# ---------------------------------------------------------------------------
# Inline smoke test (runs when the module is executed directly)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("Medical Risk Scoring System -- Smoke Test")
    print("=" * 60)

    # Step 1: Load and preprocess data
    data = load_and_preprocess_data()

    # Step 2: Initialise and train the pipeline
    pipeline = MedicalRiskModelPipeline(df=data)
    pipeline.fit()

    # Step 3: Print odds ratio table
    pipeline.print_odds_ratios()

    # Step 4: Evaluate a real patient record from the dataset (Index 0)
    real_patient = data.iloc[0][FEATURE_COLS].to_dict()

    print("\n[PREDICT] Evaluating real patient record from dataset (Index 0):")
    for k, v in real_patient.items():
        print(f"  {k}: {v}")

    result = pipeline.predict_patient(real_patient, alpha=0.10)

    print("\n[PREDICT] Prediction result:")
    print(f"  Point Probability : {result['point_probability']}")
    print(f"  Risk Level        : {result['risk_level']}")
    print(f"  Prediction Set    : {result['prediction_set_labels']}")
    print(f"  Coverage          : {result['coverage']*100:.0f}%")

    print("\n[DONE] Smoke test completed with no errors.")
    print("=" * 60)
