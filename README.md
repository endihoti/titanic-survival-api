# Titanic Survival Prediction API

A Dockerized **FastAPI** service that predicts whether a Titanic passenger would have survived, using a Random Forest model trained in [titanic-ml-training](https://github.com/endihoti/titanic-ml-training).

**[titanic-ml-training](https://github.com/endihoti/titanic-ml-training) trains the model → this repo serves it.**

## Features
- Input validation with **Pydantic** (passenger class, sex, age, family aboard, fare, port)
- The same feature engineering as in training (family size, title, age and fare groups), so predictions match the trained model
- Returns the prediction, the survival probability, a confidence level and a readable passenger profile
- Single and batch prediction endpoints
- Docker image with a built-in **health check**

## Endpoints
| Method | Path | Description |
|---|---|---|
| GET | `/` | Health status, whether the model is loaded, model accuracy |
| POST | `/predict` | Predict survival for one passenger |
| POST | `/predict-batch` | Predict survival for a list of passengers |
| GET | `/model-info` | Model type, training date, accuracy, features, preprocessing |
| GET | `/docs` | Interactive Swagger documentation |

## Example
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Pclass": 3, "Sex": "male", "Age": 25, "SibSp": 0, "Parch": 0, "Fare": 8.05, "Embarked": "S"}'
```
```json
{
  "survived": 0,
  "survival_probability": 0.076,
  "prediction_confidence": "High",
  "passenger_profile": {"class": "Class 3", "gender": "male", "age_group": "Adult", "family_size": 1,
                        "traveling_alone": true, "fare_level": "Low", "embarkation_port": "Southampton"}
}
```
For comparison, a 30-year-old first-class woman gets a survival probability of 0.96.

## How to run
1. The trained model (Random Forest, **81.6% test accuracy**) is already in `models/`. To retrain it, run [titanic-ml-training](https://github.com/endihoti/titanic-ml-training) and copy its `models/` folder here.
2. **Build and run with Docker:**
   ```bash
   docker build -t titanic-survival-api .
   docker run -p 8000:8000 titanic-survival-api
   ```
   Or run it without Docker:
   ```bash
   pip install -r requirements.txt
   uvicorn app:app --reload
   ```
3. Open http://localhost:8000/docs to try the API.

## Tools
Python, FastAPI, Pydantic, Uvicorn, scikit-learn, pandas, joblib, Docker
