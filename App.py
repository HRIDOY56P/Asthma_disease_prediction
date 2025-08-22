from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load model (pipeline already contains preprocessing)
model_path = r"D:\Hridoy Edu\Tuhin_asthma project\A.Prediction\xgboost_asthma_model.pkl"

try:
    model = joblib.load(model_path)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

feature_names = [
    'Age', 'Gender', 'Ethnicity', 'EducationLevel', 'BMI', 'Smoking',
    'PhysicalActivity', 'DietQuality', 'SleepQuality', 'PollutionExposure',
    'PollenExposure', 'DustExposure', 'PetAllergy', 'FamilyHistoryAsthma',
    'HistoryOfAllergies', 'Eczema', 'HayFever', 'GastroesophagealReflux',
    'LungFunctionFEV1', 'LungFunctionFVC', 'Wheezing', 'ShortnessOfBreath',
    'ChestTightness', 'Coughing', 'NighttimeSymptoms', 'ExerciseInduced'
]

@app.route('/')
def home():
    return render_template('newinfo.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('newinfo.html', error="Model could not be loaded.")

    try:
        # Collect input data from form without forcing float conversion
        input_data = {name: request.form[name] for name in feature_names}
        
        # Convert to DataFrame
        input_df = pd.DataFrame([input_data])

        # Predict directly (pipeline handles preprocessing)
        prediction = model.predict(input_df)[0]

        if prediction == 1:
            return render_template('output1.html')
        else:
            return render_template('output2.html')

    except Exception as e:
        print(f"Prediction error: {e}")
        return render_template('newinfo.html', error="Invalid input. Please check your fields.")

if __name__ == '__main__':
    app.run(debug=True)
