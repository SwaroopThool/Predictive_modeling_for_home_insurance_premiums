from flask import Flask, request, jsonify, render_template
import config
from Project_app.utils import HomeInsurancePrediction

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index2.html")

@app.route("/predict_premium", methods=["POST"])
def predict_premium():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON received"}), 400

        # Pass raw dict as keyword arguments
        obj = HomeInsurancePrediction(**data)
        result = obj.predict_ins()
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=config.PORT_NUMBER, debug=True)
