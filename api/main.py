"""
Loan Approval Prediction API - FastAPI Backend
"""
import pickle
import os
import sys
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd

def get_base_path():
    """Return the correct base path whether running as script or frozen EXE."""
    if getattr(sys, 'frozen', False):
        # When frozen by PyInstaller, _MEIPASS contains all bundled datas
        # (models/, api/static/ as defined in the .spec file)
        return sys._MEIPASS
    # Running as plain Python script
    return r"E:\ML- My Project"

BASE_DIR = get_base_path()

app = FastAPI(
    title="Loan Approval Prediction API",
    description="API للتنبؤ بموافقة القروض — مشروع تعلم الآلة",
    version="2.0"
)

# Static files
static_dir = os.path.join(BASE_DIR, "api", "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Paths
MODEL_PATH  = os.path.join(BASE_DIR, "models", "best_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
NAME_PATH   = os.path.join(BASE_DIR, "models", "best_model_name.txt")

model  = None
scaler = None
model_name = "Unknown"

@app.on_event("startup")
def load_model():
    global model, scaler, model_name
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        with open(MODEL_PATH,  'rb') as f: model  = pickle.load(f)
        with open(SCALER_PATH, 'rb') as f: scaler = pickle.load(f)
        if os.path.exists(NAME_PATH):
            with open(NAME_PATH, 'r') as f: model_name = f.read().strip()
        print(f"✅ Model loaded: {model_name}")
    else:
        print("⚠️  Model files not found. Run training_and_evaluation.py first.")

class LoanInput(BaseModel):
    no_of_dependents: int
    education: int              # 0 = Graduate, 1 = Not Graduate
    self_employed: int          # 0 = No, 1 = Yes
    income_annum: float
    loan_amount: float
    loan_term: float
    cibil_score: float
    residential_assets_value: float
    commercial_assets_value: float
    luxury_assets_value: float
    bank_asset_value: float
    # Engineered features (auto-calculated if not provided)
    total_assets: float = None
    loan_to_income: float = None
    asset_coverage: float = None

@app.get("/")
def read_root():
    return FileResponse(os.path.join(BASE_DIR, "api", "static", "index.html"))

@app.get("/model-info")
def model_info():
    return {"model_name": model_name, "status": "ready" if model else "not_loaded"}

@app.post("/predict")
def predict_loan(data: LoanInput):
    if not model or not scaler:
        return {"error": "النموذج غير متوفر. يرجى تشغيل ملف التدريب أولاً."}

    # Build feature dict — calculate engineered features if not sent
    total_assets    = data.total_assets    if data.total_assets    is not None \
                      else (data.residential_assets_value + data.commercial_assets_value +
                            data.luxury_assets_value + data.bank_asset_value)
    loan_to_income  = data.loan_to_income  if data.loan_to_income  is not None \
                      else data.loan_amount / (data.income_annum + 1)
    asset_coverage  = data.asset_coverage  if data.asset_coverage  is not None \
                      else total_assets / (data.loan_amount + 1)

    features = {
        'no_of_dependents':           data.no_of_dependents,
        'education':                  data.education,
        'self_employed':              data.self_employed,
        'income_annum':               data.income_annum,
        'loan_amount':                data.loan_amount,
        'loan_term':                  data.loan_term,
        'cibil_score':                data.cibil_score,
        'residential_assets_value':   data.residential_assets_value,
        'commercial_assets_value':    data.commercial_assets_value,
        'luxury_assets_value':        data.luxury_assets_value,
        'bank_asset_value':           data.bank_asset_value,
        'total_assets':               total_assets,
        'loan_to_income':             loan_to_income,
        'asset_coverage':             asset_coverage,
    }

    df      = pd.DataFrame([features])
    scaled  = scaler.transform(df)
    pred    = model.predict(scaled)[0]
    prob    = model.predict_proba(scaled)[0][1]
    status  = "Approved" if pred == 1 else "Rejected"

    # Reason
    reason = None
    if status == "Rejected":
        if data.cibil_score < 500:
            reason = "درجة الائتمان منخفضة جداً (أقل من 500)"
        elif data.cibil_score < 600:
            reason = "درجة الائتمان بحاجة إلى تحسين (أقل من 600)"
        elif loan_to_income > 5:
            reason = "مبلغ القرض مرتفع جداً مقارنة بالدخل السنوي"
        elif asset_coverage < 0.5:
            reason = "قيمة الأصول غير كافية لتغطية مبلغ القرض"
        else:
            reason = "المعايير المالية لا تستوفي شروط الموافقة"

    return {
        "status":      status,
        "probability": round(float(prob), 4),
        "confidence":  f"{prob*100:.1f}%",
        "reason":      reason,
        "model_used":  model_name
    }
