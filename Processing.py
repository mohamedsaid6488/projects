import pickle 
import pandas as pd
import numpy as np
from sklearn.preprocessing import PowerTransformer

#-------------------------------------------
SCHEMA_COLUMNS = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean',
    'smoothness_mean', 'compactness_mean', 'concavity_mean',
    'concavepoints_mean', 'symmetry_mean', 'fractal_dimension_mean',
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
    'compactness_se', 'concavity_se', 'concavepoints_se', 'symmetry_se',
    'fractal_dimension_se', 'radius_worst', 'texture_worst',
    'perimeter_worst', 'area_worst', 'smoothness_worst',
    'compactness_worst', 'concavity_worst', 'concavepoints_worst',
    'symmetry_worst', 'fractal_dimension_worst'
]




#---------------------------------------------


with open('/home/mohamed/projects/data_analysis/mohamed_data/breast-cancer_broject/brest_canser/pkl_file/scaler.pkl','rb') as f :
    scaler=pickle.load(f)
with open('/home/mohamed/projects/data_analysis/mohamed_data/breast-cancer_broject/brest_canser/pkl_file/xgb_model1.pkl','rb') as f:
    model=pickle.load(f)    
with open('/home/mohamed/projects/data_analysis/mohamed_data/breast-cancer_broject/brest_canser/pkl_file/pt1.pkl','rb')as f:
    pt=pickle.load(f)    

#------------------------------------------------------
def procissing (input_data)    :
    input_data = input_data[SCHEMA_COLUMNS]
    cols_to_log = [
    "area_mean",
    "compactness_mean",
    "concavity_mean",
    "radius_se",
    "texture_se",
    "perimeter_se",
    "area_se",
    "smoothness_se",
    "compactness_se",
    "concavity_se",
    "symmetry_se",
    "fractal_dimension_se",
    "area_worst",
    "fractal_dimension_worst"
]
    transformed_data = pt.transform(input_data[cols_to_log])
    input_data[cols_to_log] = pd.DataFrame(transformed_data, columns=cols_to_log, index=input_data.index)

#------------------------------------
    data_scaled_values=scaler.transform(input_data)
    data_scaled = pd.DataFrame(data_scaled_values, columns=input_data.columns)
    predicted_class = model.predict(data_scaled)[0] 

    return   predicted_class  

#--------------------------


