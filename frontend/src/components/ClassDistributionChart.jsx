import { ArcElement, Chart as ChartJS, Legend, Tooltip } from "chart.js";
import { Pie } from "react-chartjs-2";

ChartJS.register(ArcElement, Tooltip, Legend);

const ClassDistributionChart = ({ classDistribution }) => {
  const labels = ["Legitimate (0)", "Fraud (1)"];
  const data = {
    labels,
    datasets: [
      {
        label: "Transactions",
        data: [classDistribution["0"] ?? 0, classDistribution["1"] ?? 0],
        backgroundColor: ["#59a14f", "#e15759"]
      }
    ]
  };

  return (
    <div className="card">
      <h3>Dataset Class Distribution</h3>
      <div className="pie-wrap">
        <Pie
          data={data}
          options={{
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
              legend: {
                position: "bottom",
                labels: {
                  color: "#e2e8f0"
                }
              }
            }
          }}
        />
      </div>
    </div>
  );
};

export default ClassDistributionChart;
