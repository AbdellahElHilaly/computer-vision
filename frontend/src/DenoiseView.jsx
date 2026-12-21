import { useEffect, useRef, useState } from "react";
import { Play, Wand2 } from "lucide-react";
import { drawingRequest, fetchDenoise, fetchNoise } from "./api.js";
import DrawingPad from "./DrawingPad.jsx";
import { formatMetric, ReverseFrames, ReverseImage } from "./ReversePreview.jsx";

export default function DenoiseView({ sample, seed, step }) {
  const [startingImage, setStartingImage] = useState(null);
  const [completedRun, setCompletedRun] = useState(null);
  const [activeStep, setActiveStep] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [source, setSource] = useState("mnist");
  const [drawing, setDrawing] = useState(null);
  const request = useRef(null);

  useEffect(() => {
    setCompletedRun(null);
    setError(null);
    setLoading(false);
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      try {
        if (source === "drawing" && !drawing) return;
        const { image } = source === "drawing"
          ? await drawingRequest("noise", drawing.pixels, step, seed, controller.signal)
          : await fetchNoise({ sampleId: sample.id, step, seed }, controller.signal);
        if (!controller.signal.aborted) setStartingImage({ step, source, drawing, image });
      } catch {
        if (!controller.signal.aborted) setStartingImage({ step, source, drawing, failed: true });
      }
    }, 50);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
      request.current?.abort();
    };
  }, [sample.id, step, seed, source, drawing]);

  async function startDenoising() {
    const controller = new AbortController();
    request.current?.abort();
    request.current = controller;
    setError(null);
    setLoading(true);
    try {
      const result = source === "drawing"
        ? await drawingRequest("denoise", drawing.pixels, step, seed, controller.signal)
        : await fetchDenoise(sample.id, step, seed, controller.signal);
      if (controller.signal.aborted) return;
      setCompletedRun(result);
      setActiveStep(0);
    } catch (failure) {
      if (!controller.signal.aborted) setError(failure.message);
    } finally {
      if (!controller.signal.aborted) setLoading(false);
    }
  }

  const preview = startingImage?.step === step && startingImage.source === source
    && startingImage.drawing === drawing ? startingImage : null;
  const run = completedRun?.frames[0].step === step ? completedRun : null;
  const initialImage = preview?.image ?? run?.frames[0].image;
  const active = run?.frames.find((frame) => frame.step === activeStep);

  return (
    <section className="preview-panel" aria-label="Processus inverse du DDPM">
      <header className="panel-heading denoise-heading">
        <h2><Wand2 size={16} aria-hidden="true" /> Processus inverse du DDPM</h2>
        <div className="source-controls" role="group" aria-label="Source et débruitage">
          <button className="secondary-button" type="button" aria-pressed={source === "mnist"} onClick={() => { setSource("mnist"); setDrawing(null); }}>MNIST</button>
          <button className="secondary-button" type="button" aria-pressed={source === "drawing"} onClick={() => setSource("drawing")}>Dessiner</button>
          <button className="secondary-button" type="button" disabled={loading || (source === "drawing" && !drawing)} onClick={startDenoising}>
            <Play size={14} aria-hidden="true" />
            Lancer le débruitage
          </button>
        </div>
      </header>
      {loading && <p className="reverse-status" role="status">Débruitage en cours…</p>}
      {error && <p className="reverse-status reverse-error" role="alert">{error}</p>}
      <div className={`image-comparison reverse-comparison${source === "drawing" ? " drawing-comparison" : ""}`} aria-busy={loading}>
        {source === "drawing" && <DrawingPad onDrawing={setDrawing} />}
        <ReverseImage title="Image originale" caption={source === "drawing" ? "Dessin" : `Chiffre ${sample.label}`} image={source === "drawing" ? drawing?.image : sample.image} />
        <ReverseImage
          title="Image de départ"
          caption={`t = ${step}`}
          image={initialImage}
          status={source === "drawing" && !drawing ? "Dessinez un chiffre." : preview?.failed ? "Aperçu indisponible" : "Calcul de l’aperçu…"}
        />
        <ReverseImage title="Reconstruction" caption={active ? `t = ${active.step}` : "—"} image={active?.image} />
      </div>
      {run && (
        <div className="reverse-results">
          <ReverseFrames frames={run.frames} activeStep={activeStep} onSelect={setActiveStep} label="Étapes du débruitage" />
          <p className="science-note">
            MSE du bruit sur {run.test_samples} images de test{" "}
            <b className="mono">{formatMetric.format(run.test_mse)}</b>
            {" · "}Prédiction nulle {formatMetric.format(run.zero_prediction_mse)}
            {" · "}{run.updates} itérations d’entraînement
            {" · "}Débruitage en {formatMetric.format(run.seconds)} s
          </p>
        </div>
      )}
    </section>
  );
}
