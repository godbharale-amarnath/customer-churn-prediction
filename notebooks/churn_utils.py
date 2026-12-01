"""Helper: preprocessing pipeline जो Notebook 03 आणि 04 मध्ये वापरतो."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ADDONS = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']

def add_features(df):
    """नवीन features बनवतो. फक्त त्याच row ची माहिती वापरतो, म्हणून leakage नाही."""
    d = df.copy()
    d['tenure_group'] = pd.cut(d.TenureMonths, [-1,12,24,48,72], labels=['0-12','13-24','25-48','49-72']).astype(str)
    d['NumAddOns'] = sum((d[c]=='Yes').astype(int) for c in ADDONS)
    d['HighSupportCalls'] = (d.SupportCallsLast90Days>=2).astype(int)
    return d

def get_preprocessor(X):
    num = X.select_dtypes(include='number').columns.tolist()
    cat = [c for c in X.columns if c not in num]
    num_pipe = Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=True)),('sc',StandardScaler())])
    cat_pipe = Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))])
    return ColumnTransformer([('num',num_pipe,num),('cat',cat_pipe,cat)])
