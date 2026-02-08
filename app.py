import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the saved pipeline (preprocessing + model) at startup
pipeline = joblib.load("model/titanic_model.pkl")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        inputs = {
            "pclass": int(request.form["pclass"]),
            "sex": request.form["sex"],
            "age": float(request.form["age"]),
            "sibsp": int(request.form["sibsp"]),
            "parch": int(request.form["parch"]),
            "fare": float(request.form["fare"]),
            "embarked": request.form["embarked"],
        }

        # Build a single-row DataFrame with the same column names used in training
        df = pd.DataFrame([inputs])

        prediction = pipeline.predict(df)[0]
        proba = pipeline.predict_proba(df)[0]
        confidence = round(proba[prediction] * 100, 1)

        return render_template(
            "result.html",
            prediction=prediction,
            confidence=confidence,
            inputs=inputs,
        )
    except Exception as e:
        return render_template("index.html", error=str(e))


if __name__ == "__main__":
    app.run(debug=True)
