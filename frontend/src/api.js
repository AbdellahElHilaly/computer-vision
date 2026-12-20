async function readJson(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

export function fetchSamples(signal) {
  return readJson("/api/samples", signal);
}

export function fetchNoise({ sampleId, step, seed, row, column }, signal) {
  const query = new URLSearchParams({ step, seed, row, column });
  return readJson(`/api/samples/${sampleId}/noise?${query}`, signal);
}
