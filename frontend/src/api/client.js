const BASE = import.meta.env.VITE_API_BASE || '/api'

async function get(path, params = {}) {
  const url = new URL(BASE + path, window.location.origin)
  Object.entries(params).forEach(([key, value]) => {
    if (value !== undefined && value !== null && value !== '') {
      url.searchParams.set(key, value)
    }
  })
  const response = await fetch(url)
  let body
  try {
    body = await response.json()
  } catch (error) {
    throw new Error(`接口返回不是 JSON（HTTP ${response.status}）`)
  }
  if (!response.ok || !body.ok) {
    throw new Error(body?.error?.message || `HTTP ${response.status}`)
  }
  return body.data
}

export const api = {
  health: () => get('/health'),
  overview: () => get('/overview'),
  chartFilters: () => get('/charts/filters'),
  charts: (params) => get('/charts', params),
  markets: () => get('/markets'),
  market: (region, limit = 20) => get(`/markets/${region}`, { limit }),
  episode: (uri) => get(`/episodes/${encodeURIComponent(uri)}`),
  topics: (model) => get('/topics', { model }),
  topic: (model, topicId) => get(`/topics/${model}/${topicId}`),
  seeds: () => get('/seeds'),
  recommend: (seedId, scheme) => get('/recommend', { seed_id: seedId, scheme }),
  similar: (episodeUri, scheme = 'A', topK = 10) =>
    get('/similar', { episode_uri: episodeUri, scheme, top_k: topK }),
  evaluation: () => get('/evaluation'),
}
