import os
import pickle

import numpy as np
from flask import Flask, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# -------------------- LOAD MODEL --------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(BASE_DIR, "model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)


@app.route("/")
def test():
    return "API is working 🚀"


@app.route("/<Gender>/<Married>/<Dependents>/<Education>/<Self_Employed>/<int:ApplicantIncome>/<int:CoapplicantIncome>/<int:LoanAmount>/<int:Credit_History>/<Property_Area>")
def home(Gender, Married, Dependents, Education, Self_Employed,
         ApplicantIncome, CoapplicantIncome, LoanAmount,
         Credit_History, Property_Area):
    try:
        p = [
            1 if Gender.casefold() == "male" else 0,
            0 if Married.casefold() == "yes" else 1,
            int(Dependents),
            0 if Education.casefold() == "graduate" else 1,
            0 if Self_Employed.casefold() == "yes" else 1,
        ]

        scaled = scaler.transform([[ApplicantIncome, CoapplicantIncome, LoanAmount]])
        p.extend(scaled[0])
        p.append(Credit_History)

        area = Property_Area.casefold()
        p.append(2 if area == "rural" else 0 if area == "semiurban" else 1)

        predict = model.predict(np.array([p]))

        return jsonify({
            "result": "HURRAY!!! ELIGIBLE FOR LOAN"
            if predict[0] == 0
            else "OOPS!!! NOT ELIGIBLE FOR LOAN"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
