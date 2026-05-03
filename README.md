# Credit Card Fraud Detection Using Machine Learning

This project detects fraudulent card transactions using the required models:

- Random Forest
- XGBoost
- Isolation Forest
- Autoencoder (implemented using `MLPRegressor`)
- Logistic Regression

The backend is built with Flask and the frontend is built with React + Chart.js.

## Project Structure

- `backend/train_models.py` - Data preprocessing, model training, evaluation, and joblib export
- `backend/app.py` - Flask API for analytics, sample inputs, and prediction
- `backend/models/` - Saved model files (`.joblib`)
- `backend/artifacts/metrics.json` - Model comparison metrics for dashboard
- `frontend/public/credit-bg.png` - Background image used by UI theme
- `frontend/` - React dashboard with navbar pages, charts, and prediction form
- `PROJECT_REPORT.md` - Full project documentation report

## 1) Install Backend Dependencies

```bash
cd backend
pip install -r requirements.txt
```

## 2) Train and Save Models

```bash
python train_models.py
```

After this step, all models are saved in `backend/models/` using `joblib`.

## 3) Start Flask Backend

```bash
python app.py
```

Backend API runs at `http://127.0.0.1:5000`.

## 4) Install and Start React Frontend

```bash
cd ../frontend
npm install
npm run dev
```

Frontend runs at `http://127.0.0.1:5173`.

## API Endpoints

- `GET /api/health` - Service health check
- `GET /api/analytics` - Dataset info, metrics, supported models, sample inputs, and model-wise confusion matrices
- `POST /api/predict` - Predict fraud for one transaction using selected model (`model_name`)

## Frontend Features

- Navbar with pages: `Home`, `Charts`, `Real-Time Prediction`
- Model comparison bar chart + detailed metrics table
- Confusion matrix card (2x2) for selected model in Charts page
- Class distribution pie chart (compact view)
- Model selector for prediction (`Random Forest`, `XGBoost`, `Logistic Regression`, `Isolation Forest`, `Autoencoder`)
- One-click sample filling:
  - `Fill Legit Sample` (from first `Class=0` row in dataset)
  - `Fill Fraud Sample` (from first `Class=1` row in dataset)
- Improved UI theme with background image, hover effects, and styled cards

## Notes

- Input features for prediction are: `V1` to `V28` and `Amount`.
- `V1` to `V28` are anonymized numerical features from the dataset.
- Prediction response is model-specific (not majority voting).
