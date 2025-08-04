from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Initialize FastAPI app
app = FastAPI()

# Load the trained model
model = joblib.load("iris_model.pkl")

# Define the input data structure (Request Body Schema)
class IrisRequest(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

# Create Prediction API Endpoint
@app.post("/predict")
def predict_species(data: IrisRequest):
    # Prepare data for prediction
    input_data = np.array([[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]])
    
    # Make prediction
    prediction_index = model.predict(input_data)[0]
    
    # Map prediction index to species name
    species_mapping = {0: "Iris-setosa", 1: "Iris-versicolor", 2: "Iris-virginica"}
    species_name = species_mapping[prediction_index]
    
    # Return the prediction result
    return {"species": species_name}
