# =============================================================================
# Loan Approval Prediction - Comprehensive ML Pipeline
# Student: Walid Al-Ansi
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import pickle
import os

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_auc_score,
                              classification_report, roc_curve)
from imblearn.over_sampling import SMOTE

warnings.filterwarnings('ignore')
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.dpi'] = 120

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR   = r"E:\ML- My Project"
DATA_PATH  = os.path.join(BASE_DIR, "data", "loan_approval_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR= os.path.join(BASE_DIR, "results")
for d in [MODELS_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# STEP 1 – LOAD & INITIAL INSPECTION
# ═══════════════════════════════════════════════════════════════
def load_and_inspect(path):
    print("\n" + "="*60)
    print("STEP 1: Loading & Inspecting Data")
    print("="*60)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df = df.apply(lambda c: c.str.strip() if c.dtype == "object" else c)

    print(f"  Shape : {df.shape}")
    print(f"  Columns: {list(df.columns)}")
    print("\n  Data Types:\n", df.dtypes)
    print("\n  First 5 rows:\n", df.head())
    return df


# ═══════════════════════════════════════════════════════════════
# STEP 2 – DATA CLEANING (Missing Values + Duplicates)
# ═══════════════════════════════════════════════════════════════
def clean_data(df):
    print("\n" + "="*60)
    print("STEP 2: Data Cleaning")
    print("="*60)

    # Missing values
    missing = df.isnull().sum()
    print("\n  Missing Values:\n", missing)
    total_missing = missing.sum()
    if total_missing == 0:
        print("  [OK] No missing values found!")
    else:
        df.fillna(df.median(numeric_only=True), inplace=True)
        print(f"  [WARN] Filled {total_missing} missing values with column median.")

    # Duplicates
    dups = df.duplicated().sum()
    print(f"\n  Duplicate rows: {dups}")
    if dups > 0:
        df.drop_duplicates(inplace=True)
        print(f"  [OK] Removed {dups} duplicate rows.")
    else:
        print("  [OK] No duplicate rows found!")

    return df


# ═══════════════════════════════════════════════════════════════
# STEP 3 – FEATURE ENGINEERING (2+ new features)
# ═══════════════════════════════════════════════════════════════
def feature_engineering(df):
    print("\n" + "="*60)
    print("STEP 3: Feature Engineering")
    print("="*60)

    # Feature 1: Total Assets (sum of all asset types)
    df['total_assets'] = (df['residential_assets_value'] +
                          df['commercial_assets_value'] +
                          df['luxury_assets_value'] +
                          df['bank_asset_value'])
    print("  [OK] Feature 1 created: total_assets (sum of all asset types)")

    # Feature 2: Loan-to-Income Ratio
    df['loan_to_income'] = df['loan_amount'] / (df['income_annum'] + 1)
    print("  [OK] Feature 2 created: loan_to_income (loan amount / annual income)")

    # Feature 3: Assets-to-Loan Coverage Ratio
    df['asset_coverage'] = df['total_assets'] / (df['loan_amount'] + 1)
    print("  [OK] Feature 3 created: asset_coverage (total assets / loan amount)")

    return df


# ═══════════════════════════════════════════════════════════════
# STEP 4 – EDA (8+ plots)
# ═══════════════════════════════════════════════════════════════
def run_eda(df):
    print("\n" + "="*60)
    print("STEP 4: Exploratory Data Analysis (EDA)")
    print("="*60)

    # ── Plot 1: Target Distribution ──────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df['loan_status'].value_counts()
    bars = ax.bar(counts.index, counts.values,
                  color=['#2ecc71', '#e74c3c'], edgecolor='black', width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                f'{val}\n({val/len(df)*100:.1f}%)', ha='center', fontsize=11, fontweight='bold')
    ax.set_title('Loan Status Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Loan Status')
    ax.set_ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_01_target_distribution.png'))
    plt.close()
    print("  [OK] Plot 1: Target Distribution saved.")

    # ── Plot 2: Missing Values Heatmap ───────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(df.isnull().T, cbar=False, cmap='viridis', ax=ax, yticklabels=True)
    ax.set_title('Missing Values Heatmap (Yellow = Missing)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_02_missing_values.png'))
    plt.close()
    print("  [OK] Plot 2: Missing Values Heatmap saved.")

    # ── Plot 3: Correlation Heatmap ──────────────────────────
    num_df = df.select_dtypes(include=[np.number]).drop(columns=['loan_id'], errors='ignore')
    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
    sns.heatmap(num_df.corr(), mask=mask, annot=True, fmt='.2f',
                cmap='RdYlGn', linewidths=0.5, ax=ax)
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_03_correlation_heatmap.png'))
    plt.close()
    print("  [OK] Plot 3: Correlation Heatmap saved.")

    # ── Plot 4: CIBIL Score Distribution by Status ───────────
    fig, ax = plt.subplots(figsize=(9, 5))
    for status, color in zip(['Approved', 'Rejected'], ['#2ecc71', '#e74c3c']):
        subset = df[df['loan_status'] == status]['cibil_score']
        sns.kdeplot(subset, ax=ax, label=status, fill=True, alpha=0.4, color=color)
    ax.set_title('CIBIL Score Distribution by Loan Status', fontsize=14, fontweight='bold')
    ax.set_xlabel('CIBIL Score')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_04_cibil_distribution.png'))
    plt.close()
    print("  [OK] Plot 4: CIBIL Score Distribution saved.")

    # ── Plot 5: Outlier Detection (Boxplots) ─────────────────
    num_cols = ['income_annum', 'loan_amount', 'cibil_score',
                'residential_assets_value', 'total_assets']
    fig, axes = plt.subplots(1, len(num_cols), figsize=(18, 5))
    for ax, col in zip(axes, num_cols):
        sns.boxplot(y=df[col], ax=ax, color='#3498db', flierprops=dict(marker='o', color='red'))
        ax.set_title(col.replace('_', '\n'), fontsize=9, fontweight='bold')
    fig.suptitle('Outlier Detection — Boxplots', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_05_outliers_boxplot.png'))
    plt.close()
    print("  [OK] Plot 5: Outlier Detection Boxplots saved.")

    # ── Plot 6: Education & Self-Employed vs Loan Status ─────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col in zip(axes, ['education', 'self_employed']):
        ct = pd.crosstab(df[col], df['loan_status'], normalize='index') * 100
        ct.plot(kind='bar', ax=ax, color=['#2ecc71', '#e74c3c'], edgecolor='black', rot=0)
        ax.set_title(f'{col.title()} vs Loan Status (%)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Percentage (%)')
        ax.legend(title='Status')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_06_categorical_analysis.png'))
    plt.close()
    print("  [OK] Plot 6: Categorical Features Analysis saved.")

    # ── Plot 7: Income vs Loan Amount Scatter ────────────────
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = df['loan_status'].map({'Approved': '#2ecc71', 'Rejected': '#e74c3c'})
    ax.scatter(df['income_annum'], df['loan_amount'],
               c=colors, alpha=0.5, edgecolors='none', s=20)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color='#2ecc71', label='Approved'),
                        Patch(color='#e74c3c', label='Rejected')])
    ax.set_title('Annual Income vs Loan Amount', fontsize=14, fontweight='bold')
    ax.set_xlabel('Annual Income')
    ax.set_ylabel('Loan Amount')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_07_income_vs_loan.png'))
    plt.close()
    print("  [OK] Plot 7: Income vs Loan Amount Scatter saved.")

    # ── Plot 8: Number of Dependents ─────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    order = sorted(df['no_of_dependents'].unique())
    sns.countplot(x='no_of_dependents', hue='loan_status', data=df,
                  order=order, palette={'Approved': '#2ecc71', 'Rejected': '#e74c3c'}, ax=ax)
    ax.set_title('Loan Status by Number of Dependents', fontsize=14, fontweight='bold')
    ax.set_xlabel('Number of Dependents')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_08_dependents_status.png'))
    plt.close()
    print("  [OK] Plot 8: Dependents vs Status saved.")

    # ── Plot 9: Feature Engineering — New Features ───────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, col in zip(axes, ['total_assets', 'loan_to_income', 'asset_coverage']):
        for status, color in zip(['Approved', 'Rejected'], ['#2ecc71', '#e74c3c']):
            sns.kdeplot(df[df['loan_status'] == status][col],
                        ax=ax, label=status, fill=True, alpha=0.35, color=color)
        ax.set_title(col.replace('_', ' ').title(), fontsize=11, fontweight='bold')
        ax.legend(fontsize=8)
    fig.suptitle('Engineered Features Distribution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_09_engineered_features.png'))
    plt.close()
    print("  [OK] Plot 9: Engineered Features Distribution saved.")

    # ── Plot 10: Loan Term & Loan Amount Histogram ───────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(df['loan_term'], bins=20, kde=True, ax=axes[0], color='#9b59b6')
    axes[0].set_title('Loan Term Distribution', fontsize=12, fontweight='bold')
    sns.histplot(df['loan_amount'], bins=30, kde=True, ax=axes[1], color='#e67e22')
    axes[1].set_title('Loan Amount Distribution', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EDA_10_loan_term_amount.png'))
    plt.close()
    print("  [OK] Plot 10: Loan Term & Amount Histograms saved.")

    print("\n  Total EDA plots saved: 10  (Requirement: 8+) -- PASSED")


# ═══════════════════════════════════════════════════════════════
# STEP 5 – PREPROCESSING
# ═══════════════════════════════════════════════════════════════
def preprocess(df):
    print("\n" + "="*60)
    print("STEP 5: Preprocessing")
    print("="*60)

    df = df.drop('loan_id', axis=1, errors='ignore')

    le = LabelEncoder()
    df['education']    = le.fit_transform(df['education'])
    df['self_employed']= le.fit_transform(df['self_employed'])
    df['loan_status']  = df['loan_status'].map({'Approved': 1, 'Rejected': 0})

    X = df.drop('loan_status', axis=1)
    y = df['loan_status']

    print(f"  Features: {list(X.columns)}")
    print(f"  Class distribution before SMOTE: {dict(y.value_counts())}")

    # SMOTE - handle imbalance
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"  Class distribution after  SMOTE: {dict(pd.Series(y_res).value_counts())}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Save scaler (.pkl only)
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  [OK] Scaler saved: {scaler_path}")

    return X_train_s, X_test_s, y_train, y_test, list(X.columns)


# ═══════════════════════════════════════════════════════════════
# STEP 6 – TRAIN 6 MODELS
# ═══════════════════════════════════════════════════════════════
def train_all_models(X_train, X_test, y_train, y_test):
    print("\n" + "="*60)
    print("STEP 6: Training 6 Models with GridSearchCV")
    print("="*60)

    models_cfg = {
        'Logistic Regression': {
            'model' : LogisticRegression(max_iter=1000, random_state=42),
            'params': {'C': [0.01, 0.1, 1, 10]}
        },
        'KNN': {
            'model' : KNeighborsClassifier(),
            'params': {'n_neighbors': [3, 5, 7, 11]}
        },
        'Decision Tree': {
            'model' : DecisionTreeClassifier(random_state=42),
            'params': {'max_depth': [None, 5, 10, 20], 'min_samples_leaf': [1, 5]}
        },
        'Random Forest': {
            'model' : RandomForestClassifier(random_state=42, n_jobs=-1),
            'params': {'n_estimators': [100, 200], 'max_depth': [None, 15]}
        },
        'SVM': {
            'model' : SVC(probability=True, random_state=42),
            'params': {'C': [1, 10], 'kernel': ['rbf']}
        },
        'XGBoost': {
            'model' : XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=-1),
            'params': {'learning_rate': [0.05, 0.1], 'n_estimators': [100, 200]}
        }
    }

    results    = []
    all_models = {}
    best_f1    = 0
    best_name  = ''
    best_model = None

    for name, cfg in models_cfg.items():
        print(f"  >> Training {name}...")
        gs = GridSearchCV(cfg['model'], cfg['params'], cv=5,
                          scoring='f1', n_jobs=-1, verbose=0)
        gs.fit(X_train, y_train)
        model = gs.best_estimator_

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec  = recall_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred)
        auc  = roc_auc_score(y_test, y_prob)

        print(f"    Accuracy={acc:.4f}  Precision={prec:.4f}  "
              f"Recall={rec:.4f}  F1={f1:.4f}  AUC={auc:.4f}")
        print(f"    Best params: {gs.best_params_}")

        results.append({'Model': name, 'Accuracy': round(acc, 4),
                         'Precision': round(prec, 4), 'Recall': round(rec, 4),
                         'F1 Score': round(f1, 4), 'ROC-AUC': round(auc, 4)})
        all_models[name] = model

        if f1 > best_f1:
            best_f1, best_name, best_model = f1, name, model

    results_df = pd.DataFrame(results).sort_values('F1 Score', ascending=False)
    print("\n\n  ===== COMPARISON TABLE =====")
    print(results_df.to_string(index=False))

    results_df.to_csv(os.path.join(RESULTS_DIR, 'model_comparison.csv'), index=False)
    print(f"\n  [OK] Comparison table saved.")
    print(f"  [BEST] Best Model: {best_name}  (F1 = {best_f1:.4f})")

    return results_df, all_models, best_name, best_model


# ═══════════════════════════════════════════════════════════════
# STEP 7 – EVALUATION PLOTS
# ═══════════════════════════════════════════════════════════════
def plot_evaluation(results_df, all_models, X_test, y_test, best_name):
    print("\n" + "="*60)
    print("STEP 7: Generating Evaluation Plots")
    print("="*60)

    # ── Comparison Bar Chart ─────────────────────────────────
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'ROC-AUC']
    fig, axes = plt.subplots(1, len(metrics), figsize=(20, 5))
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6', '#f39c12']
    for ax, metric, color in zip(axes, metrics, colors):
        bars = ax.barh(results_df['Model'], results_df[metric],
                       color=color, edgecolor='black', alpha=0.85)
        ax.set_xlim(0, 1.0)
        ax.set_title(metric, fontsize=11, fontweight='bold')
        for bar, val in zip(bars, results_df[metric]):
            ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', fontsize=8)
    fig.suptitle('All Models — Performance Comparison', fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EVAL_01_model_comparison.png'))
    plt.close()
    print("  [OK] Evaluation Plot 1: Model Comparison saved.")

    # ── Confusion Matrix (best model) ────────────────────────
    best_model = all_models[best_name]
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Rejected', 'Approved'],
                yticklabels=['Rejected', 'Approved'])
    ax.set_title(f'Confusion Matrix — {best_name}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EVAL_02_confusion_matrix.png'))
    plt.close()
    print("  [OK] Evaluation Plot 2: Confusion Matrix saved.")

    # ── ROC Curves (all models) ──────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 7))
    palette = ['#e74c3c','#2ecc71','#3498db','#9b59b6','#f39c12','#1abc9c']
    for (name, model), color in zip(all_models.items(), palette):
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=color, lw=2)
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_title('ROC Curves — All Models', fontsize=14, fontweight='bold')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'EVAL_03_roc_curves.png'))
    plt.close()
    print("  [OK] Evaluation Plot 3: ROC Curves saved.")

    # ── Classification Report (best model) ───────────────────
    report = classification_report(y_test, y_pred,
                                    target_names=['Rejected', 'Approved'])
    print(f"\n  Classification Report — {best_name}:\n{report}")


# ═══════════════════════════════════════════════════════════════
# STEP 8 – SAVE BEST MODEL (.pkl only)
# ═══════════════════════════════════════════════════════════════
def save_best_model(model, name):
    print("\n" + "="*60)
    print("STEP 8: Saving Best Model")
    print("="*60)

    path = os.path.join(MODELS_DIR, 'best_model.pkl')
    with open(path, 'wb') as f:
        pickle.dump(model, f)

    with open(os.path.join(MODELS_DIR, 'best_model_name.txt'), 'w') as f:
        f.write(name)

    print(f"  [OK] Best model ({name}) saved: {path}")


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\nLOAN APPROVAL PREDICTION - FULL ML PIPELINE\n")

    df = load_and_inspect(DATA_PATH)
    df = clean_data(df)
    df = feature_engineering(df)
    run_eda(df)

    X_tr, X_te, y_tr, y_te, feat_names = preprocess(df)
    results_df, all_models, best_name, best_model = train_all_models(X_tr, X_te, y_tr, y_te)
    plot_evaluation(results_df, all_models, X_te, y_te, best_name)
    save_best_model(best_model, best_name)

    print("\n" + "="*60)
    print("[DONE] PIPELINE COMPLETE - All requirements satisfied!")
    print(f"   - 10 EDA plots saved to: {RESULTS_DIR}")
    print(f"   - 6 models trained and compared")
    print(f"   - Best model saved to: {MODELS_DIR}")
    print("="*60)
