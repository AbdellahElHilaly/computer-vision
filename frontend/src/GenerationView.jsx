import { useEffect, useRef, useState } from "react";
import { Play, Shuffle, Sparkles } from "lucide-react";
import { fetchGeneration, fetchGenerationNoise } from "./api.js";
import { formatMetric, ReverseFrames, ReverseImage } from "./ReversePreview.jsx";

const MAX_SEED = 2 ** 32 - 1;

export default function GenerationView() {
  const [seed, setSeed] = useState("42");
  const [noisePreview, setNoisePreview] = useState(null);
  const [run, setRun] = useState(null);
  const [activeStep, setActiveStep] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const request = useRef(null);
  const seedNumber = Number(seed);
  const requestedSeed = seed !== "" && Number.isInteger(seedNumber) && seedNumber >= 0 && seedNumber <= MAX_SEED
    ? seedNumber
    : null;

  useEffect(() => () => request.current?.abort(), []);

  useEffect(() => {
    if (requestedSeed === null) return undefined;
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        const preview = await fetchGenerationNoise(requestedSeed, controller.signal);
        if (!controller.signal.aborted) setNoisePreview(preview);
      } catch {
        if (!controller.signal.aborted) setNoisePreview({ seed: requestedSeed, failed: true });
      }
    }, 75);
    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [requestedSeed]);

  function changeSeed(nextSeed) {
    if (nextSeed === seed) return;
    setSeed(nextSeed);
    setRun(null);
    setError(null);
    setActiveStep(0);
  }

  async function startGeneration(event) {
    event.preventDefault();
    if (request.current || requestedSeed === null) return;
    const controller = new AbortController();
    request.current = controller;
    setLoading(true);
    setRun(null);
    setError(null);
    try {
      const result = await fetchGeneration(requestedSeed, controller.signal);
      if (!controller.signal.aborted) {
        setRun(result);
        setActiveStep(0);
      }
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure.message);
    } finally {
      request.current = null;
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  const preview = noisePreview?.seed === requestedSeed ? noisePreview : null;
  const initial = preview?.image ? preview : run?.frames[0];
  const initialStatus = requestedSeed === null ? "Saisissez une graine valide."
    : preview?.failed ? "Bruit initial indisponible." : "Calcul du bruit initial…";
  const active = run?.frames.find(({ step }) => step === activeStep);

  return (
    <section className="preview-panel" aria-label="Génération d’un chiffre avec le DDPM">
      <header className="panel-heading">
        <h2><Sparkles size={16} aria-hidden="true" /> Génération à partir de bruit gaussien</h2>
      </header>
      <form className="generation-controls" onSubmit={startGeneration}>
        <label htmlFor="generation-seed">
          Graine
          <input
            id="generation-seed"
            className="mono"
            type="number"
            min="0"
            max={MAX_SEED}
            step="1"
            required
            disabled={loading}
            value={seed}
            onChange={(event) => changeSeed(event.target.value)}
          />
        </label>
        <button
          className="secondary-button"
          type="button"
          disabled={loading}
          aria-label="Choisir une graine aléatoire"
          title="Choisir une graine aléatoire"
          onClick={() => changeSeed(String(crypto.getRandomValues(new Uint32Array(1))[0]))}
        >
          <Shuffle size={14} aria-hidden="true" />
        </button>
        <button className="secondary-button" type="submit" disabled={loading || requestedSeed === null}>
          <Play size={14} aria-hidden="true" /> Générer une image
        </button>
      </form>
      {loading && <p className="reverse-status" role="status">Génération en cours…</p>}
      {error && <p className="reverse-status reverse-error" role="alert">{error}</p>}
      <div className="image-comparison generation-comparison" aria-busy={loading}>
        <ReverseImage
          title="Bruit initial"
          caption={initial ? `t = ${initial.step}` : "t = 1000"}
          image={initial?.image}
          status={initialStatus}
        />
        <ReverseImage
          title={activeStep === 0 ? "Image générée" : "Étape de génération"}
          caption={active ? `t = ${active.step}` : "t = 0"}
          image={active?.image}
        />
      </div>
      {run && (
        <div className="reverse-results">
          <ReverseFrames frames={run.frames} activeStep={activeStep} onSelect={setActiveStep} label="Étapes de génération" />
          <p className="science-note">
            Graine utilisée <b className="mono">{run.seed}</b>
            {" · "}Temps du processus inverse <b className="mono">{formatMetric.format(run.seconds)} s</b>
          </p>
        </div>
      )}
    </section>
  );
}
