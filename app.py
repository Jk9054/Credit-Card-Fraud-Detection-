from flask import Flask, request, jsonify, send_from_directory
import pickle
import numpy as np
import os

app = Flask(__name__, static_folder='../frontend')

# Load your trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def index():
    return send_from_directory('../frontend', 'index.html')

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory('../frontend', path)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = np.array([data["features"]]).reshape(1, -1)  # Adjust based on your model's input
    prediction = model.predict(features)
    result = "Fraudulent" if prediction[0] == 1 else "Legitimate"
    
    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run(debug=True)
