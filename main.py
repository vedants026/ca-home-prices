import os
import joblib
import pandas as pd
import numpy as np
from train_model import train_model

MODEL_FILE = 'model.pkl'
PIPELINE_FILE = 'pipeline.pkl'

# 1. loading the csv
df = pd.read_csv('housing.csv')

if not os.path.exists(MODEL_FILE):
    # 2. Train the model
    # Returns trained_model
    train_model(df)

model = joblib.load(MODEL_FILE)
pipeline = joblib.load(PIPELINE_FILE)

test_data = pd.read_csv('input.csv')
transformed_test_data = pipeline.transform(test_data)
predictions = model.predict(transformed_test_data)
test_data['predicted_house_value'] = predictions
test_data.to_csv('output.csv', index=False)