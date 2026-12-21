export const formatMetric = new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 3 });

export function ReverseImage({ title, caption, image, status }) {
  return (
    <article className="image-panel">
      <header className="image-heading">
        <h2>{title}</h2>
        <span className="mono image-chip">{caption}</span>
      </header>
      <div className="image-stage reverse-stage">
        {image ? <img src={image} width="28" height="28" alt={title} />
          : status ? <p className="stage-message" role="status">{status}</p>
            : <span aria-hidden="true">—</span>}
      </div>
    </article>
  );
}

export function ReverseFrames({ frames, activeStep, onSelect, label }) {
  return (
    <div className="reverse-frames" role="group" aria-label={label}>
      {frames.map(({ step, image }) => (
        <button
          key={step}
          className="secondary-button reverse-frame"
          type="button"
          aria-pressed={step === activeStep}
          onClick={() => onSelect(step)}
        >
          <img src={image} width="20" height="20" alt="" />
          <span className="mono">t = {step}</span>
        </button>
      ))}
    </div>
  );
}
