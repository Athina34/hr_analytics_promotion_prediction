import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc, ConfusionMatrixDisplay

# =============================================================================
# HR ANALYTICS: CAREER STAGNATION PREDICTIVE MODELING
# =============================================================================

warnings.filterwarnings('ignore')

# -----------------------------------------------------------------------------
# VISUAL THEME
# -----------------------------------------------------------------------------
MAIN_FUCHSIA = "#FF00FF"
DARK_MAGENTA = "#8B008B"
HOT_PINK     = "#FF69B4"
LIGHT_PINK   = "#FFB6C1"

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'text.color': DARK_MAGENTA,
    'axes.labelcolor': DARK_MAGENTA,
    'xtick.color': DARK_MAGENTA,
    'ytick.color': DARK_MAGENTA,
    'axes.edgecolor': MAIN_FUCHSIA,
    'figure.facecolor': 'white'
})

def log_status(msg):
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] [SYSTEM]: {msg}")

# -----------------------------------------------------------------------------
# SMART CSV LOCATOR
# -----------------------------------------------------------------------------
def locate_data_file(filename):
    log_status(f"Αναζήτηση αρχείου: {filename}")

    # project_root/data/filename
    if os.path.exists(os.path.join("data", filename)):
        return os.path.join("data", filename)

    # src/../data/filename
    script_dir = os.path.dirname(os.path.abspath(__file__))
    rel_path = os.path.join(script_dir, "..", "data", filename)
    if os.path.exists(rel_path):
        return os.path.abspath(rel_path)

    return None

# -----------------------------------------------------------------------------
# FEATURE ENGINEERING
# -----------------------------------------------------------------------------
def apply_feature_engineering(df):
    log_status("Feature Engineering...")

    df['Stagnation'] = (df['YearsSinceLastPromotion'] >= 3).astype(int)
    df['Career_Velocity'] = df['JobLevel'] / (df['YearsAtCompany'] + 1)
    df['Income_Efficiency'] = df['MonthlyIncome'] / (df['JobLevel'] + 1)
    df['Promotion_Lag'] = df['YearsSinceLastPromotion'] / (df['YearsAtCompany'] + 1)
    df['Satisfaction_Index'] = (
        df['EnvironmentSatisfaction'] + df['JobSatisfaction']
    ) / 2

    return df

# -----------------------------------------------------------------------------
# EDA VISUALS
# -----------------------------------------------------------------------------
def create_project_visuals(df):
    log_status("Δημιουργία γραφημάτων...")

    plt.figure(figsize=(10, 6))
    sns.boxenplot(x='Stagnation', y='MonthlyIncome', data=df,
                  palette=[LIGHT_PINK, MAIN_FUCHSIA])
    plt.savefig("visual_income.png")
    plt.close()

# -----------------------------------------------------------------------------
# MACHINE LEARNING
# -----------------------------------------------------------------------------
def execute_modeling(df):
    log_status("Machine Learning Pipeline...")

    drop_cols = [
        'EmployeeCount', 'EmployeeNumber', 'Over18',
        'StandardHours', 'YearsSinceLastPromotion', 'Attrition'
    ]
    df = df.drop(columns=drop_cols)

    le = LabelEncoder()
    for col in df.select_dtypes(include='object'):
        df[col] = le.fit_transform(df[col])

    X = df.drop('Stagnation', axis=1)
    y = df['Stagnation']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(),
        "Extra Trees": ExtraTreesClassifier(),
        "AdaBoost": AdaBoostClassifier(),
        "SVM": SVC(probability=True),
        "KNN": KNeighborsClassifier()
    }

    results = []
    trained_models = {}

    for name, model in models.items():
        log_status(f"Training {name}")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results.append({"Model": name, "Accuracy": acc})
        trained_models[name] = model
        log_status(f"{name}: {acc:.4f}")

    # Επιστρέφουμε και το dict με τα μοντέλα για ROC/Confusion
    return trained_models, X_test, y_test, results

# -----------------------------------------------------------------------------
# ROC + CONFUSION MATRIX for Logistic Regression vs Random Forest
# -----------------------------------------------------------------------------
def plot_logistic_vs_random_forest(models, X_test, y_test):
    log_status("Αξιολόγηση Logistic Regression vs Random Forest...")

    lr = models["Logistic Regression"]
    rf = models["Random Forest"]

    # ROC CURVES
    lr_probs = lr.predict_proba(X_test)[:, 1]
    rf_probs = rf.predict_proba(X_test)[:, 1]

    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)

    auc_lr = auc(fpr_lr, tpr_lr)
    auc_rf = auc(fpr_rf, tpr_rf)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC={auc_lr:.3f})")
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={auc_rf:.3f})")
    plt.plot([0,1],[0,1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve – Logistic Regression vs Random Forest")
    plt.legend()
    plt.savefig("eval_roc_logistic_vs_rf.png")
    plt.close()

    # CONFUSION MATRICES
    fig, axes = plt.subplots(1,2, figsize=(12,5))
    ConfusionMatrixDisplay.from_estimator(lr, X_test, y_test, ax=axes[0], colorbar=False)
    axes[0].set_title("Confusion Matrix – Logistic Regression")
    ConfusionMatrixDisplay.from_estimator(rf, X_test, y_test, ax=axes[1], colorbar=False)
    axes[1].set_title("Confusion Matrix – Random Forest")
    plt.tight_layout()
    plt.savefig("eval_confusion_logistic_vs_rf.png")
    plt.close()

# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    TARGET_FILE = "WA_Fn-UseC_-HR-Employee-Attrition (1).csv"

    print("=" * 80)
    print("CAREER STAGNATION PREDICTION SYSTEM")
    print("=" * 80)

    csv_path = locate_data_file(TARGET_FILE)
    if not csv_path:
        log_status("❌ CSV ΔΕΝ ΒΡΕΘΗΚΕ")
        return

    log_status(f"✅ Βρέθηκε: {csv_path}")

    df = pd.read_csv(csv_path)
    df = apply_feature_engineering(df)
    create_project_visuals(df)

    models, X_test, y_test, results = execute_modeling(df)
    pd.DataFrame(results).to_csv("model_results_final.csv", index=False)

    # Νέα κλήση για να φτιάξει τα διαγράμματα ROC και Confusion
    plot_logistic_vs_random_forest(models, X_test, y_test)

    log_status("ΟΛΟΚΛΗΡΩΘΗΚΕ ΕΠΙΤΥΧΩΣ")

if __name__ == "__main__":
    main()
