import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  Title,
  Tooltip
} from "chart.js";
import { Bar } from "react-chartjs-2";

ChartJS.register(CategoryScale, LinearScale, BarElement, Title, Tooltip, Legend);

const ModelMetricsChart = ({ modelMetrics }) => {
  const labels = Object.keys(modelMetrics);
  const accuracyData = labels.map((name) => modelMetrics[name].accuracy);
  const precisionData = labels.map((name) => modelMetrics[name].precision);
  const recallData = labels.map((name) => modelMetrics[name].recall);
  const f1Data = labels.map((name) => modelMetrics[name].f1);

  const data = {
    labels,
    datasets: [
      { label: "Accuracy", data: accuracyData, backgroundColor: "#4e79a7" },
      { label: "Precision", data: precisionData, backgroundColor: "#f28e2b" },
      { label: "Recall", data: recallData, backgroundColor: "#e15759" },
      { label: "F1 Score", data: f1Data, backgroundColor: "#76b7b2" }
    ]
  };

  return (
    <div className="card">
      <h3>Model Comparison</h3>
      <Bar
        data={data}
        options={{
          responsive: true,
          plugins: {
            legend: {
              position: "top",
              labels: { color: "#e2e8f0" }
            }
          },
          scales: {
            x: {
              ticks: { color: "#cbd5e1" },
              grid: { color: "rgba(148, 163, 184, 0.2)" }
            },
            y: {
              min: 0,
              max: 1,
              ticks: { color: "#cbd5e1" },
              grid: { color: "rgba(148, 163, 184, 0.2)" }
            }
          }
        }}
      />
    </div>
  );
};

export default ModelMetricsChart;
