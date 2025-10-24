import numpy as np
from flask import Flask, request, jsonify, render_template
import joblib

# Initialize the Flask app
app = Flask(__name__)

# --- Load the Model and Features ---
# Load the trained machine learning model
try:
    model = joblib.load('model.pkl')
except FileNotFoundError:
    print("Error: 'model.pkl' not found. Please run 'train_and_save_model.py' first.")
    model = None

# Load the list of feature names
try:
    model_features = joblib.load('model_features.pkl')
except FileNotFoundError:
    print("Error: 'model_features.pkl' not found. Please run 'train_and_save_model.py' first.")
    model_features = None

# --- Define Routes ---

@app.route('/')
def home():
    """Renders the home page with the input form."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles the prediction request from the form."""
    if not model or not model_features:
        return render_template('index.html', prediction_text='Error: Model not loaded. Please check server logs.')

    try:
        # Get all the values from the form
        form_values = request.form
        
        # Create the feature array in the correct order
        # Convert all values to integers
        features = []
        for col in model_features:
            value = form_values.get(col)
            if value is None:
                # This handles the case where a checkbox might not be sent if unchecked
                # But for our <select>, it should always be present.
                # Defaulting to 0 if missing for any reason.
                features.append(0)
            else:
                features.append(int(value))

        # Create a 2D array for the model prediction
        final_features = [np.array(features)]
        
        # Make the prediction
        prediction = model.predict(final_features)
        
        # Format the output
        output = round(prediction[0], 2)
        
        # Send the prediction back to the HTML page
        return render_template('index.html', prediction_text=f'Predicted House Price: ${output:,.2f}')

    except Exception as e:
        print(f"Error during prediction: {e}")
        return render_template('index.html', prediction_text=f'Error: Invalid input. Please check all fields. ({e})')

if __name__ == "__main__":
  
    app.run(debug=True)
