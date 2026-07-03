from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")


@app.route("/", methods=["GET", "POST"])
def home():

    prediction = ""

    if request.method == "POST":

        age = int(request.form["age"])
        gender = int(request.form["gender"])
        country = int(request.form["country"])
        stage = int(request.form["stage"])
        family = int(request.form["family"])
        smoking = int(request.form["smoking"])
        bmi = float(request.form["bmi"])
        cholesterol = float(request.form["cholesterol"])
        hypertension = int(request.form["hypertension"])
        asthma = int(request.form["asthma"])
        cirrhosis = int(request.form["cirrhosis"])
        other_cancer = int(request.form["other_cancer"])
        treatment = int(request.form["treatment"])

        features = np.array([[
            age,
            gender,
            country,
            stage,
            family,
            smoking,
            bmi,
            cholesterol,
            hypertension,
            asthma,
            cirrhosis,
            other_cancer,
            treatment
        ]])

        result = model.predict(features)[0]

        if result == 1:
            prediction = "✅ Patient Survived"

        else:
            prediction = "❌ Patient Did Not Survive"

    return render_template("forms.html", prediction=prediction)


if __name__ == "__main__":
    app.run(debug=True)