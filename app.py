from flask import Flask, jsonify, render_template, request

from src.DeepLearningClassification.entity.customer import ACCOUNT, FIELDS, PROFILE
from src.DeepLearningClassification.pipeline.prediction_pipeline import ModelUnavailable, load_current_pipeline


app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    example = request.method == "GET"
    values = {f.name: f.example for f in FIELDS} if example else request.form.to_dict()
    error = report = result = None
    status = 200
    try:
        pipeline = load_current_pipeline()
        report = pipeline.report
        result = pipeline.predict(values)
    except ValueError as exc:
        error, status = str(exc), 400
    except ModelUnavailable as exc:
        error, status = str(exc), 503
    return render_template(
        "index.html", groups=(("Customer profile", PROFILE), ("Account activity", ACCOUNT)),
        values=values, report=report, result=result, error=error, example=example,
    ), status


@app.post("/api/predict")
def predict():
    if not request.is_json:
        return jsonify(error="Send one customer as application/json."), 415
    try:
        values = request.get_json(silent=True)
        return jsonify(load_current_pipeline().predict(values))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except ModelUnavailable as exc:
        return jsonify(error=str(exc)), 503


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
