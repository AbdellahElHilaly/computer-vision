async function readJson(path, signal, options = {}) {
  const response = await fetch(path, { signal, ...options });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : `Erreur HTTP ${response.status}`);
  }
  return response.json();
}

export function drawingRequest(action, pixels, step, seed, signal) {
  return readJson(`/api/drawing/${action}`, signal, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pixels, step, seed }),
  });
}

export function compareSingle(seed, signal, sampleId, step) {
  const query = new URLSearchParams({ seed });
  if (sampleId != null) {
    query.set("sample_id", sampleId);
    query.set("step", step);
  }
  return readJson(`/api/comparison/single?${query}`, signal);
}

export function fetchSamples(signal) {
  return readJson("/api/samples", signal);
}

export function fetchNoise({ sampleId, step, seed, row, column }, signal) {
  const query = new URLSearchParams({ step, seed });
  if (row != null) query.set("row", row);
  if (column != null) query.set("column", column);
  return readJson(`/api/samples/${sampleId}/noise?${query}`, signal);
}

export function fetchDenoise(sampleId, step, seed, signal) {
  const query = new URLSearchParams({ step, seed });
  return readJson(`/api/samples/${sampleId}/denoise?${query}`, signal);
}

export function fetchGeneration(seed, signal) {
  const query = new URLSearchParams({ seed });
  return readJson(`/api/generate?${query}`, signal);
}

export function fetchGenerationNoise(seed, signal) {
  const query = new URLSearchParams({ seed });
  return readJson(`/api/generate/noise?${query}`, signal);
}
