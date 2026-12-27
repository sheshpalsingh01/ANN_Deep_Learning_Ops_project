# ANN_Deep_Learning_Ops_project

## Run the churn app

From this project directory, activate the `ml_llmops` environment and make sure
`dataset/Churn_Modelling.csv` is present. Train once, then start the local web app.

```bash
python -m pip install -r requirements.txt
python main.py
python app.py
```

Open [Retention Studio](http://127.0.0.1:5000). The initial score uses the example
profile shown in the form. Change the inputs and select **Run prediction**.
The model validation panel shows held-out metrics and a confusion matrix.

## Run with Docker

The serving image uses the exported LiteRT model and installs only the Flask,
NumPy and LiteRT runtime dependencies; it does not include TensorFlow, training
data or tracking tools. Keep `deploy/churn.zip` in version control and regenerate
it with `python scripts/export_serving_model.py` after selecting a new model.

```bash
docker compose up --build
```

Open [Retention Studio](http://127.0.0.1:5000). To build and run without Compose:

```bash
docker build -t ann-churn-app .
docker run --rm -p 5000:5000 ann-churn-app
```

The GitHub Actions workflow runs the test suite, builds and smoke-tests the
container, and publishes passing builds from `main` and `v*` tags to GHCR at
`ghcr.io/sheshpalsingh01/ann_deep_learning_ops_project`. It uses the repository's
`GITHUB_TOKEN`; enable Actions to create packages if publishing is disabled in
the repository settings.

## Training and validation

`python main.py` runs ingestion, validates the source against `schema.yaml`,
and creates stratified training, validation and test sets. The default split is
65% / 15% / 20%. Transformation excludes the customer ID, row number and
surname. It fits preprocessing on the training set. The Keras ANN uses validation
loss for early stopping and restores the best weights before test evaluation.

Each run writes its preprocessor, transformed splits, Keras model, training
history and evaluation report under `artifacts/churn_model/<version>/`.
After evaluation succeeds, `artifacts/churn_model/current` selects the bundle for
serving. The UI, API and command line load that same version. Edit `params.yaml`
and retrain to change the split, network settings or decision threshold.

Use `python main.py --track` to record training and test metrics in the project's
DagsHub MLflow experiment. Local training works offline.

## Predict one customer

The app accepts one profile at `POST /api/predict`.

```bash
curl -sS http://127.0.0.1:5000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"CreditScore":650,"Geography":"France","Gender":"Female","Age":40,"Tenure":3,"Balance":60000,"NumOfProducts":2,"HasCrCard":1,"IsActiveMember":1,"EstimatedSalary":75000}'
```

The response contains `churn_probability`, `predicted_class` (1 for churn),
`threshold` and `model_version`. With a profile saved as `customer.json`, run
inference directly from a terminal or use [the inference notebook](research/02_test.ipynb).

```bash
python -m src.DeepLearningClassification.pipeline.prediction_pipeline customer.json
python -m unittest discover -s test -p '*_test.py'
```

## DagsHub tracking

Run these commands from the project root in the `ml_llmops` environment. Set
`secret_access_key` in the project's `.env` to your DagsHub access token.
The HTTPS DVC remote and MLflow both use that token for authentication.

```bash
python -m pip install -r requirements.txt
python scripts/configure_dvc.py
dvc status --cloud
```

The setup command writes the DVC credential to the Git-ignored
`.dvc/config.local`. Run it again after rotating the token. DVC tracks
`dataset/Churn_Modelling.csv` through `dataset/Churn_Modelling.csv.dvc`.
Use `dvc add dataset/Churn_Modelling.csv` after changing the source data.
`dvc push` publishes the tracked CSV to the configured public DagsHub repository.
Once uploaded, `dvc pull` restores the version referenced by the pointer.

Run [the exploratory ANN training notebook](research/01_modelprep.ipynb) with `research/`
as its working directory. Each training run records its parameters and per-epoch
training and validation loss and accuracy in the **ANN churn classification**
experiment. [Open MLflow on DagsHub](https://dagshub.com/sheshpalsingh2024/ANN_Deep_Learning_Ops_project.mlflow).
