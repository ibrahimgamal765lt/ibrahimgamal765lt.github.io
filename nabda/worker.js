importScripts('nabda.js');
let model;
onmessage = ({ data }) => {
  if (data.index) { model = new Nabda(data.index, data.buffer, data.config); return; }
  const t = performance.now(), r = model.run(data.sig, data.leads);
  postMessage({ id: data.id, scores: r.scores, probs: model.probabilities(r.scores), map: r.map, ms: performance.now() - t });
};
