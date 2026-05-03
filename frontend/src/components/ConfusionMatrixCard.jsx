const toTitle = (value) =>
  value
    .split("_")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");

const ConfusionMatrixCard = ({ confusionMatrices, selectedModel }) => {
  const matrix = confusionMatrices?.[selectedModel] ?? [
    [0, 0],
    [0, 0]
  ];

  const tn = matrix?.[0]?.[0] ?? 0;
  const fp = matrix?.[0]?.[1] ?? 0;
  const fn = matrix?.[1]?.[0] ?? 0;
  const tp = matrix?.[1]?.[1] ?? 0;

  return (
    <div className="card">
      <h3>Confusion Matrix ({toTitle(selectedModel)})</h3>
      <div className="cm-wrap">
        <div className="cm-grid">
          <div className="cm-cell cm-label">Actual \ Predicted</div>
          <div className="cm-cell cm-label">Legitimate (0)</div>
          <div className="cm-cell cm-label">Fraud (1)</div>

          <div className="cm-cell cm-label">Legitimate (0)</div>
          <div className="cm-cell">{tn.toLocaleString()}</div>
          <div className="cm-cell">{fp.toLocaleString()}</div>

          <div className="cm-cell cm-label">Fraud (1)</div>
          <div className="cm-cell">{fn.toLocaleString()}</div>
          <div className="cm-cell">{tp.toLocaleString()}</div>
        </div>
      </div>
      <p className="cm-note">
        TN: True Negative, FP: False Positive, FN: False Negative, TP: True Positive
      </p>
    </div>
  );
};

export default ConfusionMatrixCard;
