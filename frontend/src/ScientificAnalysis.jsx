import katex from "katex";
import { Crosshair, FlaskConical } from "lucide-react";

export const IMAGE_SIZE = 28;

const pixelMoves = {
  ArrowUp: [-1, 0],
  ArrowDown: [1, 0],
  ArrowLeft: [0, -1],
  ArrowRight: [0, 1],
};
const decimalFormat = new Intl.NumberFormat("fr-FR", {
  minimumFractionDigits: 4,
  maximumFractionDigits: 4,
});
const forwardEquation = katex.renderToString(
  String.raw`x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1 - \bar{\alpha}_t}\,\varepsilon`,
);

function limitCoordinate(coordinate) {
  return Math.min(IMAGE_SIZE - 1, Math.max(0, coordinate));
}

export function PixelImage({ src, alt, label, pixel, showMarker, onSelect }) {
  const { row, column } = pixel;

  function selectWithPointer(event) {
    if (event.detail === 0) {
      onSelect(pixel);
      return;
    }
    const bounds = event.currentTarget.getBoundingClientRect();
    onSelect({
      row: limitCoordinate(Math.floor(((event.clientY - bounds.top) / bounds.height) * IMAGE_SIZE)),
      column: limitCoordinate(Math.floor(((event.clientX - bounds.left) / bounds.width) * IMAGE_SIZE)),
    });
  }

  function selectWithKeyboard(event) {
    const move = pixelMoves[event.key];
    if (!move) return;
    event.preventDefault();
    onSelect({
      row: limitCoordinate(row + move[0]),
      column: limitCoordinate(column + move[1]),
    });
  }

  return (
    <button
      className="pixel-image"
      type="button"
      aria-label={`Choisir un pixel · ${label} · ligne ${row}, colonne ${column}`}
      title="Cliquez sur un pixel ou utilisez les flèches."
      onClick={selectWithPointer}
      onKeyDown={selectWithKeyboard}
    >
      <img src={src} width={IMAGE_SIZE} height={IMAGE_SIZE} alt={alt} draggable={false} />
      {showMarker && (
        <span
          className="pixel-marker"
          aria-hidden="true"
          style={{
            top: `${(row / IMAGE_SIZE) * 100}%`,
            left: `${(column / IMAGE_SIZE) * 100}%`,
            width: `${100 / IMAGE_SIZE}%`,
            height: `${100 / IMAGE_SIZE}%`,
          }}
        />
      )}
    </button>
  );
}

function NumericEquation({ frame }) {
  const number = (value) => value.toFixed(4).replace(".", "{,}");
  const { x_0, epsilon, x_t } = frame.pixel;
  const terms = [
    `x_t \\simeq ${number(frame.signal_weight)} \\times (${number(x_0)})`,
    `+ ${number(frame.noise_weight)} \\times (${number(epsilon)})`,
    `\\simeq ${number(x_t)}`,
  ];

  return (
    <div className="equation-substitution" aria-label="Calcul au pixel sélectionné">
      {terms.map((term, index) => (
        <span key={index} dangerouslySetInnerHTML={{ __html: katex.renderToString(term) }} />
      ))}
    </div>
  );
}

export function ScientificAnalysis({ open, pixel, frame, error }) {
  const values = frame?.pixel;
  const displayNumber = (value) => value === undefined ? "—" : decimalFormat.format(value);

  return (
    <section id="scientific-analysis" className="science-panel" aria-labelledby="science-title" hidden={!open}>
      <header className="panel-heading">
        <h2 id="science-title"><FlaskConical size={16} aria-hidden="true" /> Analyse scientifique</h2>
        <span className="mono science-step">t = {frame?.step ?? "…"}</span>
      </header>
      <div className="science-grid">
        <section className="science-section" aria-labelledby="pixel-title" aria-busy={!frame && !error}>
          <div className="science-section-heading">
            <h3 id="pixel-title"><Crosshair size={14} aria-hidden="true" /> Pixel</h3>
            <span className="mono pixel-coordinates">Ligne {pixel.row} · Col. {pixel.column}</span>
          </div>
          <dl className="pixel-values">
            <div>
              <dt>Original <span>x₀</span></dt>
              <dd className="mono">{displayNumber(values?.x_0)}</dd>
            </div>
            <div>
              <dt>Bruit <span>ε</span></dt>
              <dd className="mono">{displayNumber(values?.epsilon)}</dd>
            </div>
            <div>
              <dt>Résultat <span>xₜ</span></dt>
              <dd className="mono">{displayNumber(values?.x_t)}</dd>
            </div>
          </dl>
          <p className="science-note">
            {values
              ? <>Gris affiché sur 255 <b className="mono">{values.original_gray} → {values.displayed_gray}</b></>
              : error ? "Valeurs momentanément indisponibles." : "Calcul du pixel en cours…"}
          </p>
        </section>
        <section className="science-section" aria-labelledby="equation-title">
          <h3 id="equation-title">Équation</h3>
          <div className="equation-value" dangerouslySetInnerHTML={{ __html: forwardEquation }} />
          {frame ? <NumericEquation frame={frame} /> : <div className="equation-substitution" aria-hidden="true" />}
          <p className="science-note">x₀ est normalisé dans [−1, 1]. xₜ est calculé avant conversion en niveau de gris.</p>
        </section>
      </div>
    </section>
  );
}
