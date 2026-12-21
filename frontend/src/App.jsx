import { useEffect, useState } from "react";
import {
  ArrowRight, BookOpen, Image, Layers2, RotateCcw, Shuffle,
} from "lucide-react";
import { fetchNoise, fetchSamples } from "./api.js";
import { LabShell, useLabPage } from "./LabShell.jsx";
import DenoiseView from "./DenoiseView.jsx";
import ComparisonView from "./ComparisonView.jsx";
import GenerationView from "./GenerationView.jsx";
import { IMAGE_SIZE, PixelImage, ScientificAnalysis } from "./ScientificAnalysis.jsx";

const INITIAL_STEP = 200;
const INITIAL_SEED = 42;
const STEP_PRESETS = Array.from({ length: 10 }, (_, index) => 5 + index * 10);
const percentFormat = new Intl.NumberFormat("fr-FR", {
  style: "percent",
  maximumFractionDigits: 1,
});

function SamplePicker({ samples, activeId, onSelect }) {
  return (
    <fieldset className="controls-section">
      <legend>MNIST</legend>
      <div className="samples">
        {samples.map(({ id, label, image }) => (
          <button
            key={id}
            type="button"
            className="sample"
            aria-label={`Choisir le chiffre ${label}`}
            aria-pressed={id === activeId}
            onClick={() => onSelect(id)}
          >
            <img src={image} width="28" height="28" alt="" />
            <span><span className="sample-prefix">Chiffre </span>{label}</span>
          </button>
        ))}
      </div>
    </fieldset>
  );
}

function DiffusionTimeline({ step, maxStep, onStep }) {
  const fraction = step / maxStep;
  const currentPercent = percentFormat.format(fraction);

  return (
    <div className="diffusion-timeline">
      <div className="range-heading">
        <label htmlFor="step">Étape de diffusion</label>
        <output className="mono range-value" htmlFor="step">
          {currentPercent} <span className="range-count">· {step} / {maxStep}</span>
        </output>
      </div>
      <input
        id="step"
        className="step-range"
        type="range"
        min="0"
        max={maxStep}
        value={step}
        aria-valuetext={`${currentPercent}, étape ${step} sur ${maxStep}`}
        style={{ "--progress": `${fraction * 100}%` }}
        onChange={(event) => onStep(Number(event.target.value))}
      />
    </div>
  );
}

function StepPresets({ step, maxStep, onStep }) {
  return (
    <div className="step-presets" role="group" aria-label="Étapes prédéfinies">
      {STEP_PRESETS.map((percent) => {
        const presetStep = Math.round((maxStep * percent) / 100);
        return (
          <button
            key={percent}
            className="secondary-button step-preset"
            type="button"
            aria-pressed={step === presetStep}
            onClick={() => onStep(presetStep)}
          >
            <span className="preset-icon" aria-hidden="true" style={{ "--preset-fill": `${percent}%` }} />
            {percentFormat.format(percent / 100)}
          </button>
        );
      })}
    </div>
  );
}

function SeedControl({ seed, onShuffle }) {
  return (
    <div className="controls-section seed-row">
      <div className="seed-heading">
        <span>Graine</span>
        <button
          className="secondary-button"
          type="button"
          aria-label="Changer la graine"
          title="Changer la graine"
          onClick={onShuffle}
        >
          <Shuffle size={13} aria-hidden="true" />
        </button>
      </div>
      <b className="mono">{seed}</b>
    </div>
  );
}

function ImagePanel({ title, caption, image, alt, selection, noisy = false, children }) {
  return (
    <article className="image-panel">
      <header className="image-heading">
        <h2>{title}</h2>
        <span className="mono image-chip">{caption}</span>
      </header>
      <div className={`image-stage${noisy ? " image-stage-noisy" : ""}`}>
        {image && <PixelImage src={image} alt={alt} label={title} {...selection} />}
        {children}
      </div>
    </article>
  );
}

function Preview({ sample, preview, loading, error, onRetry, step, maxStep, onStep, selection }) {
  return (
    <section className="preview-panel" aria-label="Aperçu de la diffusion">
      <header className="panel-heading">
        <h2><Layers2 size={16} aria-hidden="true" /> Diffusion directe</h2>
        <span className="mono image-dimensions">28 × 28 px</span>
      </header>
      <div className="image-comparison">
        <ImagePanel
          title="Image originale"
          caption="t = 0"
          image={sample.image}
          alt={`Image originale du chiffre ${sample.label}`}
          selection={selection}
        />
        <span className="compare-arrow" aria-hidden="true"><ArrowRight size={16} /></span>
        <ImagePanel
          title="Image bruitée"
          caption={preview ? `t = ${preview.step}` : "—"}
          image={preview?.image}
          alt={`Chiffre ${sample.label} bruité à l’étape ${preview?.step}`}
          selection={selection}
          noisy
        >
          {loading && !preview && <p className="stage-message" role="status">Calcul en cours…</p>}
          {error && <div className="stage-message stage-error" role="alert">
            <p>Le calcul a échoué.</p>
            <button className="secondary-button" type="button" onClick={onRetry}>Réessayer</button>
          </div>}
        </ImagePanel>
      </div>
      <DiffusionTimeline step={step} maxStep={maxStep} onStep={onStep} />
    </section>
  );
}

export default function App() {
  const page = useLabPage();
  const isNoisePage = page.id === "bruitage";
  const isDenoisePage = page.id === "debruitage";
  const usesSample = isNoisePage || isDenoisePage;
  const [catalog, setCatalog] = useState(null);
  const [catalogError, setCatalogError] = useState(false);
  const [catalogAttempt, setCatalogAttempt] = useState(0);
  const [sampleId, setSampleId] = useState(null);
  const [step, setStep] = useState(INITIAL_STEP);
  const [denoiseStep, setDenoiseStep] = useState(INITIAL_STEP);
  const [seed, setSeed] = useState(INITIAL_SEED);
  const [pixel, setPixel] = useState({ row: IMAGE_SIZE / 2, column: IMAGE_SIZE / 2 });
  const [analysisOpen, setAnalysisOpen] = useState(true);
  const [result, setResult] = useState(null);
  const [previewAttempt, setPreviewAttempt] = useState(0);
  const { row, column } = pixel;

  useEffect(() => {
    const controller = new AbortController();
    fetchSamples(controller.signal).then(
      (data) => {
        setCatalog(data);
        setSampleId(data.samples.find(({ label }) => label === 7)?.id ?? data.samples[0]?.id);
      },
      () => {
        if (!controller.signal.aborted) setCatalogError(true);
      },
    );
    return () => controller.abort();
  }, [catalogAttempt]);

  useEffect(() => {
    if (!isNoisePage || sampleId == null) return undefined;
    const controller = new AbortController();
    const params = { sampleId, step, seed, row, column, attempt: previewAttempt };
    const timer = window.setTimeout(() => {
      fetchNoise(params, controller.signal).then(
        (preview) => {
          if (!controller.signal.aborted) setResult({ ...params, preview: { ...preview, step } });
        },
        () => {
          if (!controller.signal.aborted) setResult({ ...params, error: true });
        },
      );
    }, 50);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [isNoisePage, sampleId, step, seed, row, column, previewAttempt]);

  const sample = catalog?.samples.find(({ id }) => id === sampleId);
  const resultIsCurrent = result !== null && result.sampleId === sampleId && result.step === step
    && result.seed === seed && result.row === row && result.column === column
    && result.attempt === previewAttempt;
  const previewError = resultIsCurrent && result.error;
  const preview = result?.sampleId === sampleId ? result.preview : undefined;
  const headerActions = isNoisePage && sample && (
    <button
      type="button"
      className="secondary-button theory-toggle"
      aria-expanded={analysisOpen}
      aria-controls="scientific-analysis"
      onClick={() => setAnalysisOpen((open) => !open)}
    >
      <BookOpen size={14} aria-hidden="true" />
      Théorie
    </button>
  );
  const actions = (
    <div className="action-bar">
      <h1>{page.title}</h1>
      {(page.id === "generation" || page.id === "comparaison") && (
        <nav className="generation-tabs" aria-label="Génération et comparaison">
          <a href="#generation" aria-current={page.id === "generation" ? "page" : undefined}>Génération</a>
          <a href="#comparaison" aria-current={page.id === "comparaison" ? "page" : undefined}>DDPM et GAN</a>
        </nav>
      )}
    </div>
  );

  const sidebar = usesSample && sample ? (
    <>
      <SamplePicker samples={catalog.samples} activeId={sampleId} onSelect={setSampleId} />
      <SeedControl
        seed={seed}
        onShuffle={() => setSeed(crypto.getRandomValues(new Uint32Array(1))[0])}
      />
    </>
  ) : undefined;
  const rightActions = usesSample && sample ? (
    <>
      {isDenoisePage && (
        <div className="vertical-step-control">
          <label htmlFor="reverse-step">Étape</label>
          <output className="mono" htmlFor="reverse-step">{denoiseStep}</output>
          <input
            id="reverse-step"
            type="range"
            min="1"
            max={catalog.max_step}
            value={denoiseStep}
            aria-label="Étape de départ"
            aria-valuetext={`Étape ${denoiseStep} sur ${catalog.max_step}`}
            onChange={(event) => setDenoiseStep(Number(event.target.value))}
          />
          <span className="mono">/ {catalog.max_step}</span>
        </div>
      )}
      {isNoisePage && (
        <div className="noise-commands" role="group" aria-label="Commandes du bruitage">
          <button
            className="secondary-button clean-image-command"
            type="button"
            aria-label="Voir l’image sans bruit"
            aria-pressed={step === 0}
            onClick={() => setStep(0)}
          >
            <Image size={14} aria-hidden="true" />
            <span>Sans bruit</span>
          </button>
          <button
            className="secondary-button"
            type="button"
            aria-label="Réinitialiser le bruitage"
            title="Réinitialiser le bruitage"
            onClick={() => {
              setStep(INITIAL_STEP);
              setSeed(INITIAL_SEED);
              setPreviewAttempt((attempt) => attempt + 1);
            }}
          >
            <RotateCcw size={16} aria-hidden="true" />
          </button>
        </div>
      )}
      <StepPresets
        step={isDenoisePage ? denoiseStep : step}
        maxStep={catalog.max_step}
        onStep={isDenoisePage ? setDenoiseStep : setStep}
      />
    </>
  ) : undefined;

  let content;
  if (page.id === "generation") {
    content = <GenerationView />;
  } else if (page.id === "comparaison") {
    content = <ComparisonView samples={catalog?.samples ?? []} />;
  } else if (!sample) {
    content = (
      <div className="catalog-message" role={catalogError ? "alert" : "status"}>
        {catalogError ? (
          <>
            <p>Impossible de charger MNIST. Vérifiez que FastAPI est démarré.</p>
            <button className="secondary-button" type="button" onClick={() => {
              setCatalogError(false);
              setCatalogAttempt((attempt) => attempt + 1);
            }}>Réessayer</button>
          </>
        ) : <p>Chargement de MNIST…</p>}
      </div>
    );
  } else if (isDenoisePage) {
    content = (
      <DenoiseView
        key={`${sample.id}:${seed}`}
        sample={sample}
        seed={seed}
        step={denoiseStep}
      />
    );
  } else {
    content = (
      <>
        <Preview
          sample={sample}
          preview={preview}
          loading={!resultIsCurrent}
          error={previewError}
          onRetry={() => setPreviewAttempt((attempt) => attempt + 1)}
          step={step}
          maxStep={catalog.max_step}
          onStep={setStep}
          selection={{
            pixel,
            showMarker: analysisOpen,
            onSelect: (position) => {
              setPixel(position);
              setAnalysisOpen(true);
            },
          }}
        />
        <ScientificAnalysis
          open={analysisOpen}
          pixel={pixel}
          frame={resultIsCurrent ? preview : undefined}
          error={previewError}
        />
      </>
    );
  }

  return (
    <LabShell page={page} headerActions={headerActions} actions={actions} sidebar={sidebar} rightActions={rightActions}>
      {content}
    </LabShell>
  );
}
