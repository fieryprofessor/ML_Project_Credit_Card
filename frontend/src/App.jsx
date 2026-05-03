import { useEffect, useMemo, useState } from "react";
import { getAnalytics, predictFraud } from "./api/client";
import ClassDistributionChart from "./components/ClassDistributionChart";
import ConfusionMatrixCard from "./components/ConfusionMatrixCard";
import ModelMetricsChart from "./components/ModelMetricsChart";
import ModelMetricsTable from "./components/ModelMetricsTable";

const toTitle = (value) =>
  value
    .split("_")
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");

const formatDetailValue = (key, value) => {
  if (typeof value !== "number") {
    return String(value);
  }
  if (key === "fraud_probability") {
    return `${(value * 100).toFixed(2)}%`;
  }
  return value.toFixed(6);
};

const App = () => {
  const [analytics, setAnalytics] = useState(null);
  const [predictionResult, setPredictionResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedModel, setSelectedModel] = useState("random_forest");
  const [activePage, setActivePage] = useState("home");

  const featureColumns = useMemo(() => analytics?.feature_columns ?? [], [analytics]);

  const [formData, setFormData] = useState({});

  useEffect(() => {
    // Fetch model analytics once to populate charts and build input form.
    const loadAnalytics = async () => {
      try {
        const data = await getAnalytics();
        setAnalytics(data);
        const initial = {};
        (data.feature_columns || []).forEach((col) => {
          initial[col] = 0;
        });
        setFormData(initial);
      } catch (err) {
        setError("Unable to load analytics. Start backend and retrain models.");
      }
    };
    loadAnalytics();
  }, []);

  const handleChange = (key, value) => {
    setFormData((prev) => ({ ...prev, [key]: Number(value) }));
  };

  const handlePredict = async (event) => {
    event.preventDefault();
    setLoading(true);
    setError("");
    try {
      const result = await predictFraud({ ...formData, model_name: selectedModel });
      setPredictionResult(result);
    } catch (err) {
      setError("Prediction failed. Check Flask backend logs.");
    } finally {
      setLoading(false);
    }
  };

  const fillSample = (kind) => {
    const sample = analytics?.sample_inputs?.[kind];
    if (sample) {
      setFormData(sample);
    }
  };

  if (!analytics) {
    return <div className="container loading">Loading dashboard data...</div>;
  }

  return (
    <div className="page">
      <div className="container">
        <header className="hero">
          <h1>Credit Card Fraud Detection Dashboard</h1>
          <p className="subtitle">
            Models used: Random Forest, XGBoost, Isolation Forest, Autoencoder, Logistic Regression
          </p>
          <div className="stats-row">
            <div className="stat-chip">
              <span>Total Rows</span>
              <strong>{analytics.dataset_shape?.[0]?.toLocaleString() ?? "N/A"}</strong>
            </div>
            <div className="stat-chip">
              <span>Legitimate</span>
              <strong>{(analytics.class_distribution?.["0"] ?? 0).toLocaleString()}</strong>
            </div>
            <div className="stat-chip">
              <span>Fraud</span>
              <strong>{(analytics.class_distribution?.["1"] ?? 0).toLocaleString()}</strong>
            </div>
            <div className="stat-chip active">
              <span>Selected Model</span>
              <strong>{toTitle(selectedModel)}</strong>
            </div>
          </div>
        </header>

        <nav className="navbar">
          <button
            type="button"
            className={`nav-item ${activePage === "home" ? "active" : ""}`}
            onClick={() => setActivePage("home")}
          >
            Home
          </button>
          <button
            type="button"
            className={`nav-item ${activePage === "charts" ? "active" : ""}`}
            onClick={() => setActivePage("charts")}
          >
            Charts
          </button>
          <button
            type="button"
            className={`nav-item ${activePage === "predict" ? "active" : ""}`}
            onClick={() => setActivePage("predict")}
          >
            Real-Time Prediction
          </button>
        </nav>

        {error && <div className="alert">{error}</div>}

        {activePage === "home" && (
          <section className="card">
            <h3>Project Home</h3>
            <p className="home-text">
              This dashboard compares five fraud detection models and supports real-time
              transaction prediction using features V1-V28 and Amount. Use the Charts tab for
              detailed analytics and the Real-Time Prediction tab to test single transactions.
            </p>
            <div className="home-badges">
              <span>Random Forest</span>
              <span>XGBoost</span>
              <span>Logistic Regression</span>
              <span>Isolation Forest</span>
              <span>Autoencoder</span>
            </div>
          </section>
        )}

        {activePage === "charts" && (
          <section className="charts-stack">
            <div className="card">
              <h3>Chart Model Selector</h3>
              <label className="model-selector">
                Select Model for Confusion Matrix
                <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
                  <option value="random_forest">Random Forest</option>
                  <option value="xgboost">XGBoost</option>
                  <option value="logistic_regression">Logistic Regression</option>
                  <option value="isolation_forest">Isolation Forest</option>
                  <option value="autoencoder">Autoencoder</option>
                </select>
              </label>
            </div>
            <ModelMetricsChart modelMetrics={analytics.model_metrics} />
            <ModelMetricsTable modelMetrics={analytics.model_metrics} />
            <ConfusionMatrixCard
              confusionMatrices={analytics.confusion_matrices}
              selectedModel={selectedModel}
            />
            <ClassDistributionChart classDistribution={analytics.class_distribution} />
          </section>
        )}

        {activePage === "predict" && (
          <>
            <div className="card">
              <h3>Real-Time Prediction Form</h3>
              <label className="model-selector">
                Select Model
                <select value={selectedModel} onChange={(e) => setSelectedModel(e.target.value)}>
                  <option value="random_forest">Random Forest</option>
                  <option value="xgboost">XGBoost</option>
                  <option value="logistic_regression">Logistic Regression</option>
                  <option value="isolation_forest">Isolation Forest</option>
                  <option value="autoencoder">Autoencoder</option>
                </select>
              </label>

              <div className="sample-actions">
                <button type="button" className="secondary-btn" onClick={() => fillSample("legitimate")}>
                  Fill Legit Sample
                </button>
                <button type="button" className="secondary-btn fraud-btn" onClick={() => fillSample("fraud")}>
                  Fill Fraud Sample
                </button>
              </div>

              <form onSubmit={handlePredict} className="form-grid">
                {/* Input fields map directly to model feature columns from backend artifacts */}
                {featureColumns.map((col) => (
                  <label key={col}>
                    {col}
                    <input
                      type="number"
                      step="any"
                      value={formData[col] ?? 0}
                      onChange={(e) => handleChange(col, e.target.value)}
                    />
                  </label>
                ))}
                <button type="submit" disabled={loading}>
                  {loading ? "Predicting..." : "Predict Transaction"}
                </button>
              </form>
            </div>

            {predictionResult && (
              <div className="card result-card">
                <h3>Prediction Output</h3>
                <p>
                  Model Used: <strong>{toTitle(predictionResult.selected_model)}</strong>
                </p>
                <p className={`decision ${predictionResult.label === "Fraudulent" ? "fraud" : "safe"}`}>
                  Decision: <strong>{predictionResult.label}</strong>
                </p>
                <div className="details-grid">
                  {Object.entries(predictionResult.details || {}).map(([key, value]) => (
                    <div className="detail-item" key={key}>
                      <span>{toTitle(key)}</span>
                      <strong>{formatDetailValue(key, value)}</strong>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};

export default App;
