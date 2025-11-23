/**
 * Enhanced API Client for Healthcare Anomaly Detection System
 * Handles all API calls with proper error handling and model switching
 */

const API_BASE_URL = 'http://localhost:5000/api';

/**
 * Generic fetch wrapper with error handling
 */
async function apiFetch(endpoint, options = {}) {
  try {
    const response = await fetch(`${API_BASE_URL}${endpoint}`, {
      ...options,
      headers: {
        'Content-Type': 'application/json',
        ...options.headers,
      },
    });

    if (!response.ok) {
      throw new Error(`HTTP error! status: ${response.status}`);
    }

    return await response.json();
  } catch (error) {
    console.error(`API Error (${endpoint}):`, error);
    return null;
  }
}

/**
 * Get system health status
 */
export async function getHealth() {
  return await apiFetch('/health');
}

/**
 * Get metrics for all models
 * Returns: { randomforest: {...}, xgboost: {...}, cnnlstm: {...} }
 */
export async function getMetrics() {
  return await apiFetch('/metrics');
}

/**
 * Get real-time traffic statistics
 */
export async function getTrafficStats() {
  return await apiFetch('/traffic-stats');
}

/**
 * Get recent security alerts
 * @param {number} limit - Number of alerts to retrieve
 * @param {string} severity - Filter by severity (optional)
 */
export async function getAlerts(limit = 20, severity = null) {
  const params = new URLSearchParams();
  if (limit) params.append('limit', limit);
  if (severity) params.append('severity', severity);
  
  const query = params.toString() ? `?${params.toString()}` : '';
  return await apiFetch(`/alerts${query}`);
}

/**
 * Get attack type distribution
 */
export async function getAttackDistribution() {
  return await apiFetch('/attack-distribution');
}

/**
 * Get hourly statistics
 */
export async function getHourlyStats() {
  return await apiFetch('/hourly-stats');
}

/**
 * Get protected device status
 */
export async function getDeviceStatus() {
  return await apiFetch('/device-status');
}

/**
 * Get comprehensive statistics summary
 */
export async function getStatisticsSummary() {
  return await apiFetch('/statistics/summary');
}

/**
 * Get current active model
 */
export async function getCurrentModel() {
  return await apiFetch('/current-model');
}

/**
 * Start background processing with specified model
 * @param {string} model - Model name (randomforest, xgboost, cnnlstm)
 */
export async function startProcessing(model = 'xgboost') {
  return await apiFetch('/start-processing', {
    method: 'POST',
    body: JSON.stringify({ model }),
  });
}

/**
 * Stop background processing
 */
export async function stopProcessing() {
  return await apiFetch('/stop-processing', {
    method: 'POST',
  });
}

/**
 * Switch to a different model
 * @param {string} model - Model name (randomforest, xgboost, cnnlstm)
 */
export async function switchModel(model) {
  return await apiFetch('/model/switch', {
    method: 'POST',
    body: JSON.stringify({ model }),
  });
}

/**
 * Make a single prediction
 * @param {object} features - Feature object with data
 * @param {string} model - Model to use for prediction
 */
export async function makePrediction(features, model = 'xgboost') {
  return await apiFetch('/predict', {
    method: 'POST',
    body: JSON.stringify({
      features,
      model,
    }),
  });
}

/**
 * Batch prediction for multiple samples
 * @param {array} samples - Array of feature objects
 * @param {string} model - Model to use
 */
export async function batchPredict(samples, model = 'xgboost') {
  const predictions = [];
  
  for (const sample of samples) {
    const result = await makePrediction(sample, model);
    if (result) {
      predictions.push(result);
    }
  }
  
  return predictions;
}

/**
 * Monitor system status (polls multiple endpoints)
 * Returns combined status object
 */
export async function getSystemStatus() {
  const [health, metrics, trafficStats, currentModel] = await Promise.all([
    getHealth(),
    getMetrics(),
    getTrafficStats(),
    getCurrentModel(),
  ]);

  return {
    health,
    metrics,
    trafficStats,
    currentModel,
  };
}

/**
 * Initialize system (start processing if not already running)
 * @param {string} model - Initial model to use
 */
export async function initializeSystem(model = 'xgboost') {
  const health = await getHealth();
  
  if (health && !health.processing_active) {
    console.log(`Initializing system with model: ${model}`);
    return await startProcessing(model);
  }
  
  return health;
}

/**
 * Helper: Convert model name from frontend format to API format
 */
export function normalizeModelName(model) {
  const modelMap = {
    'randomforest': 'randomforest',
    'random forest': 'randomforest',
    'xgboost': 'xgboost',
    'cnnlstm': 'cnnlstm',
    'cnn-lstm': 'cnnlstm',
    'cnn lstm': 'cnnlstm',
  };
  
  return modelMap[model.toLowerCase()] || 'xgboost';
}

/**
 * Helper: Format metrics for display
 */
export function formatMetrics(metrics) {
  if (!metrics) return null;
  
  return {
    accuracy: typeof metrics.accuracy === 'number' ? metrics.accuracy.toFixed(2) : '0.00',
    precision: typeof metrics.precision === 'number' ? metrics.precision.toFixed(2) : '0.00',
    recall: typeof metrics.recall === 'number' ? metrics.recall.toFixed(2) : '0.00',
    f1_score: typeof metrics.f1_score === 'number' ? metrics.f1_score.toFixed(2) : '0.00',
    processingTime: typeof metrics.processingTime === 'number' ? Math.round(metrics.processingTime) : 0,
  };
}

/**
 * WebSocket support (for future real-time updates)
 */
export class RealtimeMonitor {
  constructor(onUpdate) {
    this.onUpdate = onUpdate;
    this.intervals = [];
    this.isRunning = false;
  }

  start(updateInterval = 3000) {
    if (this.isRunning) {
      console.warn('Monitor already running');
      return;
    }

    this.isRunning = true;

    // Poll different endpoints at different rates
    this.intervals.push(
      setInterval(async () => {
        const trafficStats = await getTrafficStats();
        this.onUpdate({ type: 'traffic', data: trafficStats });
      }, updateInterval)
    );

    this.intervals.push(
      setInterval(async () => {
        const alerts = await getAlerts(10);
        this.onUpdate({ type: 'alerts', data: alerts });
      }, updateInterval * 2)
    );

    this.intervals.push(
      setInterval(async () => {
        const metrics = await getMetrics();
        this.onUpdate({ type: 'metrics', data: metrics });
      }, updateInterval * 3)
    );

    console.log('Realtime monitor started');
  }

  stop() {
    this.intervals.forEach(clearInterval);
    this.intervals = [];
    this.isRunning = false;
    console.log('Realtime monitor stopped');
  }
}

export default {
  getHealth,
  getMetrics,
  getTrafficStats,
  getAlerts,
  getAttackDistribution,
  getHourlyStats,
  getDeviceStatus,
  getStatisticsSummary,
  getCurrentModel,
  startProcessing,
  stopProcessing,
  switchModel,
  makePrediction,
  batchPredict,
  getSystemStatus,
  initializeSystem,
  normalizeModelName,
  formatMetrics,
  RealtimeMonitor,
};