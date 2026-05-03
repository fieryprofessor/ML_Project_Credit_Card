const metricKeys = ["accuracy", "precision", "recall", "f1"];

const prettyName = (value) =>
  value
    .split("_")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");

const ModelMetricsTable = ({ modelMetrics }) => {
  const rows = Object.entries(modelMetrics || {});

  return (
    <div className="card">
      <h3>Detailed Model Metrics</h3>
      <div className="table-wrap">
        <table className="metrics-table">
          <thead>
            <tr>
              <th>Model</th>
              {metricKeys.map((key) => (
                <th key={key}>{key.toUpperCase()}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(([name, values]) => (
              <tr key={name}>
                <td>{prettyName(name)}</td>
                {metricKeys.map((key) => (
                  <td key={key}>{(values[key] ?? 0).toFixed(4)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export default ModelMetricsTable;
