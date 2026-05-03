"""
Week 9 Project: Customer Churn Analysis using Data Analytics
Dataset: Customer-Churn.csv
Run command: python customer_churn_analysis.py

Deliverables generated automatically in outputs/:
1. Model evaluation report (.txt)
2. Confusion matrix screenshot/image (.png)
3. Churn analysis charts (.png)
4. Feature importance report and chart
5. High-risk churn customers CSV
6. Business recommendations report
7. Trained model file (.pkl)
"""

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score

warnings.filterwarnings("ignore")

# -------------------------------
# Folder Setup
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Customer-Churn.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# -------------------------------
# Helper Functions
# -------------------------------
def save_plot(filename):
    """Save current matplotlib figure inside outputs folder."""
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def load_and_clean_data(path):
    """Load dataset and perform basic cleaning."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)

    # Convert TotalCharges from object to numeric because it contains blank values
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Fill missing TotalCharges with median value
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # Remove duplicate rows if any
    df = df.drop_duplicates()

    return df


def create_visualizations(df):
    """Create and save important EDA charts."""
    sns.set_theme(style="whitegrid")

    # 1. Churn distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="Churn")
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")
    save_plot("01_churn_distribution.png")

    # 2. Contract type vs churn
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Contract", hue="Churn")
    plt.title("Contract Type vs Churn")
    plt.xlabel("Contract Type")
    plt.ylabel("Number of Customers")
    save_plot("02_contract_type_vs_churn.png")

    # 3. Tenure vs churn
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="Churn", y="tenure")
    plt.title("Tenure vs Churn")
    plt.xlabel("Churn")
    plt.ylabel("Tenure in Months")
    save_plot("03_tenure_vs_churn.png")

    # 4. Monthly charges vs churn
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
    plt.title("Monthly Charges vs Churn")
    plt.xlabel("Churn")
    plt.ylabel("Monthly Charges")
    save_plot("04_monthly_charges_vs_churn.png")

    # 5. Payment method vs churn
    plt.figure(figsize=(11, 5))
    sns.countplot(data=df, x="PaymentMethod", hue="Churn")
    plt.title("Payment Method vs Churn")
    plt.xlabel("Payment Method")
    plt.ylabel("Number of Customers")
    plt.xticks(rotation=25, ha="right")
    save_plot("05_payment_method_vs_churn.png")

    # 6. Correlation heatmap for numeric columns
    numeric_df = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()
    numeric_df["ChurnFlag"] = df["Churn"].map({"Yes": 1, "No": 0})
    plt.figure(figsize=(7, 5))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap")
    save_plot("06_correlation_heatmap.png")


def build_model(df):
    """Train logistic regression model using preprocessing pipeline."""
    # Drop customer ID because it is an identifier, not a useful predictive feature
    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"Yes": 1, "No": 0})

    numeric_features = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features = [col for col in X.columns if col not in numeric_features]

    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return model, X_train, X_test, y_train, y_test, y_pred, y_prob, numeric_features, categorical_features


def save_evaluation(y_test, y_pred, y_prob):
    """Save model evaluation report and confusion matrix image."""
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])

    report_text = f"""
WEEK 9 PROJECT: CUSTOMER CHURN ANALYSIS USING DATA ANALYTICS

MODEL USED: Logistic Regression

Accuracy Score: {accuracy:.4f}
ROC-AUC Score: {roc_auc:.4f}

Confusion Matrix:
{cm}

Classification Report:
{report}

Interpretation:
- Accuracy shows overall correct predictions made by the model.
- Confusion matrix shows actual vs predicted churn customers.
- Precision, recall, and F1-score help evaluate churn prediction quality.
- ROC-AUC shows how well the model separates churn and non-churn customers.
"""

    report_path = os.path.join(OUTPUT_DIR, "model_evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Saved: {report_path}")

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Churn", "Churn"],
                yticklabels=["No Churn", "Churn"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Value")
    plt.ylabel("Actual Value")
    save_plot("07_confusion_matrix.png")

    return accuracy, roc_auc


def save_feature_importance(model, numeric_features, categorical_features):
    """Save feature importance from logistic regression coefficients."""
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    encoded_cat_features = cat_encoder.get_feature_names_out(categorical_features)
    all_features = np.concatenate([numeric_features, encoded_cat_features])

    importance_df = pd.DataFrame({
        "Feature": all_features,
        "Coefficient": classifier.coef_[0]
    })
    importance_df["Absolute_Importance"] = importance_df["Coefficient"].abs()
    importance_df = importance_df.sort_values(by="Absolute_Importance", ascending=False)

    csv_path = os.path.join(OUTPUT_DIR, "feature_importance.csv")
    importance_df.to_csv(csv_path, index=False)
    print(f"Saved: {csv_path}")

    plt.figure(figsize=(10, 6))
    top_features = importance_df.head(12)
    sns.barplot(data=top_features, x="Coefficient", y="Feature")
    plt.title("Top Features Affecting Customer Churn")
    plt.xlabel("Logistic Regression Coefficient")
    plt.ylabel("Feature")
    save_plot("08_feature_importance.png")


def save_high_risk_customers(df, model):
    """Predict churn probability for all customers and save high-risk list."""
    X_all = df.drop(columns=["customerID", "Churn"])
    probabilities = model.predict_proba(X_all)[:, 1]

    risk_df = df[["customerID", "tenure", "Contract", "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"]].copy()
    risk_df["Churn_Probability"] = probabilities
    risk_df["Risk_Level"] = pd.cut(
        risk_df["Churn_Probability"],
        bins=[0, 0.40, 0.70, 1.00],
        labels=["Low", "Medium", "High"],
        include_lowest=True
    )

    risk_df = risk_df.sort_values(by="Churn_Probability", ascending=False)

    path = os.path.join(OUTPUT_DIR, "high_risk_churn_customers.csv")
    risk_df.to_csv(path, index=False)
    print(f"Saved: {path}")


def save_business_recommendations(df, accuracy, roc_auc):
    """Generate simple business recommendations report."""
    churn_rate = (df["Churn"].eq("Yes").mean()) * 100
    month_to_month_churn = df[df["Contract"] == "Month-to-month"]["Churn"].eq("Yes").mean() * 100
    yearly_churn = df[df["Contract"] != "Month-to-month"]["Churn"].eq("Yes").mean() * 100

    text = f"""
BUSINESS RECOMMENDATIONS REPORT

Overall Churn Rate: {churn_rate:.2f}%
Model Accuracy: {accuracy:.2%}
ROC-AUC Score: {roc_auc:.2%}

Important Findings:
1. Month-to-month contract customers have higher churn risk.
   Month-to-month churn rate: {month_to_month_churn:.2f}%
   One/Two-year contract churn rate: {yearly_churn:.2f}%

2. Customers with low tenure are more likely to churn.
   Business should focus on new customers during the first few months.

3. Customers paying high monthly charges need special attention.
   Retention offers, discounts, or better service plans can reduce churn.

4. Electronic check users often show higher churn tendency.
   Business can encourage stable automatic payment methods.

Retention Strategies:
- Give loyalty benefits to month-to-month customers.
- Offer discounts to high-risk customers.
- Improve customer support for new customers.
- Promote long-term contracts with attractive plans.
- Track churn probability monthly using this model.
"""

    path = os.path.join(OUTPUT_DIR, "business_recommendations.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved: {path}")


def main():
    print("\n==============================")
    print("CUSTOMER CHURN ANALYSIS PROJECT")
    print("==============================\n")

    # Step 1: Load and clean data
    df = load_and_clean_data(DATA_PATH)
    print("Dataset loaded successfully")
    print("Dataset shape:", df.shape)
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nChurn Distribution:")
    print(df["Churn"].value_counts())

    # Step 2: Generate visualizations
    create_visualizations(df)

    # Step 3: Train model
    model, X_train, X_test, y_train, y_test, y_pred, y_prob, numeric_features, categorical_features = build_model(df)
    print("\nModel training completed")

    # Step 4: Evaluation
    accuracy, roc_auc = save_evaluation(y_test, y_pred, y_prob)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    # Step 5: Feature importance and high-risk customers
    save_feature_importance(model, numeric_features, categorical_features)
    save_high_risk_customers(df, model)
    save_business_recommendations(df, accuracy, roc_auc)

    # Step 6: Save trained model
    model_path = os.path.join(MODEL_DIR, "customer_churn_model.pkl")
    joblib.dump(model, model_path)
    print(f"Saved: {model_path}")

    print("\n✅ Project completed successfully!")
    print("Check the outputs folder for all deliverables.")


if __name__ == "__main__":
    main()
