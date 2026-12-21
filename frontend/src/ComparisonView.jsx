import { useEffect, useRef, useState } from "react";
import { BarChart3 } from "lucide-react";
import { compareSingle, fetchGenerationNoise, fetchNoise } from "./api.js";
import { formatMetric, ReverseImage } from "./ReversePreview.jsx";

export default function ComparisonView({ samples }) {
  const [seed, setSeed] = useState("42");
  const [source, setSource] = useState("random");
  const [sampleId, setSampleId] = useState("");
  const [step, setStep] = useState(200);
  const [noise, setNoise] = useState(null);
  const [single, setSingle] = useState(null);
  const [busy, setBusy] = useState("");
  const [actionError, setActionError] = useState(null);
  const action = useRef(null);
  const number = Number(seed);
  const valid = seed !== "" && Number.isInteger(number) && number >= 0 && number <= 4294967295;

  useEffect(() => () => action.current?.abort(), []);

  useEffect(() => {
    if (!valid) return undefined;
    const controller = new AbortController();
    const timer = window.setTimeout(() => {
      const promise = source === "mnist" && sampleId !== ""
        ? fetchNoise({ sampleId, step, seed: number }, controller.signal)
        : fetchGenerationNoise(number, controller.signal);
      promise.then(
        (value) => { if (!controller.signal.aborted) setNoise({ ...value, seed: number }); },
        () => { if (!controller.signal.aborted) setNoise({ seed: number, failed: true }); },
      );
    }, 75);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [number, valid, source, sampleId, step]);

  async function launch() {
    if (action.current || !valid) return;
    const controller = new AbortController();
    action.current = controller;
    setBusy(true);
    setActionError(null);
    try {
      const value = await compareSingle(number, controller.signal, source === "mnist" ? sampleId : null, step);
      if (!controller.signal.aborted) setSingle(value);
    } catch (failure) {
      if (!controller.signal.aborted) setActionError(failure.message);
    } finally {
      if (action.current === controller) action.current = null;
      if (!controller.signal.aborted) setBusy("");
    }
  }

  return (
    <section className="preview-panel" aria-label="Comparaison DDPM et GAN sur MNIST">
      <header className="panel-heading">
        <h2><BarChart3 size={16} aria-hidden="true" /> Comparaison sur MNIST</h2>
      </header>
      <div className="comparison-body">
        <div className="generation-controls comparison-actions">
          <label htmlFor="comparison-source">Source DDPM
            <select id="comparison-source" value={source} disabled={Boolean(busy)} onChange={(event) => {
              setSource(event.target.value);
              if (!sampleId && samples.length) setSampleId(String(samples[0].id));
              setNoise(null); setSingle(null);
            }}>
              <option value="random">Bruit gaussien</option>
              <option value="mnist" disabled={!samples.length}>Image MNIST bruitée</option>
            </select>
          </label>
          {source === "mnist" && <>
            <label htmlFor="comparison-sample">Chiffre
              <select id="comparison-sample" value={sampleId} disabled={Boolean(busy)} onChange={(event) => {
                setSampleId(event.target.value); setNoise(null); setSingle(null);
              }}>
                {samples.map((sample) => <option key={sample.id} value={sample.id}>{sample.label}</option>)}
              </select>
            </label>
            <label htmlFor="comparison-step">Étape
              <input id="comparison-step" type="number" min="1" max="1000" value={step} disabled={Boolean(busy)} onChange={(event) => {
                setStep(Number(event.target.value)); setNoise(null); setSingle(null);
              }} />
            </label>
          </>}
          <label htmlFor="comparison-seed">Graine
            <input id="comparison-seed" type="number" min="0" max="4294967295" step="1"
              required value={seed} disabled={Boolean(busy)} onChange={(event) => {
                setSeed(event.target.value);
                setSingle(null);
              }} />
          </label>
          <button type="button" className="secondary-button" disabled={!valid || Boolean(busy) || (source === "mnist" && (!sampleId || !Number.isInteger(step) || step < 1 || step > 1000))} onClick={launch}>Générer 2 images</button>
        </div>
        {busy && <p className="reverse-status" role="status">Génération en cours…</p>}
        {actionError && <p className="reverse-status reverse-error" role="alert">{actionError}</p>}
        <div className="image-comparison reverse-comparison comparison-live">
          <ReverseImage title={source === "mnist" ? "Image MNIST bruitée" : "Bruit initial DDPM"} caption={`t = ${source === "mnist" ? step : 1000}`} image={valid && noise?.seed === number ? noise.image : undefined} status={valid && noise?.failed ? "Aperçu indisponible" : undefined} />
          <ReverseImage title="Image DDPM" caption={single ? `${formatMetric.format(single.ddpm_seconds)} s` : "—"} image={single?.ddpm} />
          <ReverseImage title="Image GAN" caption={single ? `${formatMetric.format(single.gan_seconds * 1000)} ms` : "—"} image={single?.gan} />
        </div>
        <p className="science-note">Même graine pour les deux modèles. Le GAN utilise son propre vecteur aléatoire.</p>
      </div>
    </section>
  );
}
