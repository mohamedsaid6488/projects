from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel
from Processing import procissing

# 1. إعداد التطبيق
app = FastAPI()

# 2. هيكل البيانات (بسيط ومباشر)
class PatientData(BaseModel):
    radius_mean: float
    texture_mean: float
    perimeter_mean: float
    area_mean: float
    smoothness_mean: float
    compactness_mean: float
    concavity_mean: float
    concavepoints_mean: float
    symmetry_mean: float
    fractal_dimension_mean: float
    radius_se: float
    texture_se: float
    perimeter_se: float
    area_se: float
    smoothness_se: float
    compactness_se: float
    concavity_se: float
    concavepoints_se: float
    symmetry_se: float
    fractal_dimension_se: float
    radius_worst: float
    texture_worst: float
    perimeter_worst: float
    area_worst: float
    smoothness_worst: float
    compactness_worst: float
    concavity_worst: float
    concavepoints_worst: float
    symmetry_worst: float
    fractal_dimension_worst: float

# 3. الدالة الأساسية (تمرير البيانات وبس)
@app.post("/predict")
def predict_endpoint(item: PatientData):
    # تحويل البيانات لجدول (DataFrame)
    df = pd.DataFrame([item.model_dump()])
    
    # الحصول على التوقع من ملفك الثاني
    prediction = procissing(df)
    
    return {"prediction": int(prediction)}