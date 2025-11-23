import React, { useState, useEffect, useCallback } from "react";
import {
  Shield,
  AlertCircle,
  Activity,
  TrendingUp,
  Users,
  CheckCircle,
  Clock,
  RefreshCw,
} from "lucide-react";
import {
  getMetrics,
  getTrafficStats,
  getAlerts,
  getAttackDistribution,
  getDeviceStatus,
  switchModel,
  initializeSystem,
  getCurrentModel,
} from "./api/apiClient";
import "./App.css";

function App() {
  const [selectedModel, setSelectedModel] = useState("xgboost");
  const [isLoading, setIsLoading] = useState(false);
  const [systemInitialized, setSystemInitialized] = useState(false);
  
  const [metrics, setMetrics] = useState({
    accuracy: 0,
    precision: 0,
    recall: 0,
    f1_score: 0,
    processingTime: 0,
  });
  
  const [allModelMetrics, setAllModelMetrics] = useState({
    randomforest: null,
    xgboost: null,
    cnnlstm: null,
  });
  
  const [trafficStats, setTrafficStats] = useState({
    packetsPerSec: 0,
    bytesPerSec: 0,
    activeDevices: 0,
    threatLevel: "low",
  });
  
  const [alerts, setAlerts] = useState([]);
  const [distribution, setDistribution] = useState({});
  const [devices, setDevices] = useState([]);

  // Initialize system on mount
  useEffect(() => {
    const initialize = async () => {
      console.log("Initializing system...");
      const result = await initializeSystem(selectedModel);
      if (result) {
        setSystemInitialized(true);
        console.log("System initialized:", result);
      }
    };
    
    initialize();
  }, []);

  // Fetch all model metrics
  const fetchAllMetrics = useCallback(async () => {
    const data = await getMetrics();
    if (data) {
      setAllModelMetrics(data);
      
      // Update current model metrics
      if (data[selectedModel]) {
        setMetrics({
          accuracy: data[selectedModel].accuracy || 0,
          precision: data[selectedModel].precision || 0,
          recall: data[selectedModel].recall || 0,
          f1_score: data[selectedModel].f1_score || 0,
          processingTime: data[selectedModel].processingTime || 0,
        });
      }
    }
  }, [selectedModel]);

  // Handle model change
  const handleModelChange = async (newModel) => {
    if (newModel === selectedModel) return;
    
    setIsLoading(true);
    console.log(`Switching from ${selectedModel} to ${newModel}`);
    
    try {
      // Call API to switch model
      const result = await switchModel(newModel);
      
      if (result && result.status === 'success') {
        setSelectedModel(newModel);
        
        // Update metrics immediately
        if (allModelMetrics[newModel]) {
          setMetrics({
            accuracy: allModelMetrics[newModel].accuracy || 0,
            precision: allModelMetrics[newModel].precision || 0,
            recall: allModelMetrics[newModel].recall || 0,
            f1_score: allModelMetrics[newModel].f1_score || 0,
            processingTime: allModelMetrics[newModel].processingTime || 0,
          });
        }
        
        console.log("Model switched successfully:", result);
      }
    } catch (error) {
      console.error("Error switching model:", error);
    } finally {
      setIsLoading(false);
    }
  };

  // Fetch metrics periodically
  useEffect(() => {
    fetchAllMetrics();
    const interval = setInterval(fetchAllMetrics, 5000);
    return () => clearInterval(interval);
  }, [fetchAllMetrics]);

  // Update traffic stats periodically
  useEffect(() => {
    const fetchTrafficStats = async () => {
      const data = await getTrafficStats();
      if (data) {
        setTrafficStats(data);
      }
    };

    fetchTrafficStats();
    const interval = setInterval(fetchTrafficStats, 3000);
    return () => clearInterval(interval);
  }, []);

  // Update alerts periodically
  useEffect(() => {
    const fetchAlerts = async () => {
      const data = await getAlerts(10);
      if (data && Array.isArray(data)) {
        setAlerts(data);
      }
    };

    fetchAlerts();
    const interval = setInterval(fetchAlerts, 5000);
    return () => clearInterval(interval);
  }, []);

  // Fetch attack distribution and device status
  useEffect(() => {
    const fetchData = async () => {
      const distData = await getAttackDistribution();
      const devData = await getDeviceStatus();

      if (distData) setDistribution(distData);
      if (devData) setDevices(devData);
    };

    fetchData();
    const interval = setInterval(fetchData, 10000);
    return () => clearInterval(interval);
  }, []);

  const getThreatColor = (level) => {
    switch (level) {
      case "critical":
      case "high":
        return "bg-gradient-to-br from-red-500 to-red-600";
      case "medium":
        return "bg-gradient-to-br from-orange-500 to-orange-600";
      default:
        return "bg-gradient-to-br from-green-500 to-green-600";
    }
  };

  const getSeverityBadge = (severity) => {
    switch (severity) {
      case "critical":
        return "bg-red-600/30 text-red-200 border-red-500/70";
      case "high":
        return "bg-red-500/20 text-red-300 border-red-500/50";
      default:
        return "bg-orange-500/20 text-orange-300 border-orange-500/50";
    }
  };

  const metricsData = [
    {
      label: "Accuracy",
      value: metrics.accuracy,
      icon: CheckCircle,
      color: "from-blue-500 to-cyan-500",
      unit: "%",
    },
    {
      label: "Precision",
      value: metrics.precision,
      icon: Shield,
      color: "from-green-500 to-emerald-500",
      unit: "%",
    },
    {
      label: "Recall",
      value: metrics.recall,
      icon: Activity,
      color: "from-purple-500 to-pink-500",
      unit: "%",
    },
    {
      label: "F1-Score",
      value: metrics.f1_score,
      icon: TrendingUp,
      color: "from-orange-500 to-amber-500",
      unit: "%",
    },
    {
      label: "Inference Time",
      value: metrics.processingTime,
      icon: Clock,
      color: "from-red-500 to-rose-500",
      unit: "ms",
    },
  ];

  const total = Object.values(distribution).reduce((a, b) => a + b, 0);

  // Get model display name
  const getModelDisplayName = (model) => {
    const names = {
      randomforest: "Random Forest",
      xgboost: "XGBoost",
      cnnlstm: "CNN-LSTM",
    };
    return names[model] || model;
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-blue-900 to-slate-900 p-6">
      {/* Animated background effect */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none">
        <div className="absolute -top-1/2 -left-1/2 w-full h-full bg-blue-500/5 rounded-full blur-3xl animate-pulse"></div>
        <div
          className="absolute -bottom-1/2 -right-1/2 w-full h-full bg-purple-500/5 rounded-full blur-3xl animate-pulse"
          style={{ animationDelay: "1s" }}
        ></div>
      </div>

      <div className="max-w-7xl mx-auto space-y-6 relative z-10">
        {/* Header */}
        <div className="bg-gradient-to-br from-white/10 to-white/5 backdrop-blur-xl rounded-3xl p-8 border border-white/20 shadow-2xl hover:shadow-blue-500/20 transition-all duration-300">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-4">
              <div className="p-3 bg-gradient-to-br from-blue-500 to-cyan-500 rounded-2xl shadow-lg shadow-blue-500/50">
                <Shield className="w-10 h-10 text-white" />
              </div>
              <div>
                <h1 className="text-4xl font-bold bg-gradient-to-r from-white via-blue-100 to-white bg-clip-text text-transparent">
                  Healthcare Network Security Monitor
                </h1>
                <p className="text-blue-200/80 mt-2 text-lg">
                  Real-time IoMT Anomaly Detection System
                </p>
              </div>
            </div>
            <div className="flex items-center gap-4">
              <div className="text-right">
                <p className="text-sm text-blue-300 mb-2 font-semibold flex items-center gap-2 justify-end">
                  Active Model
                  {isLoading && (
                    <RefreshCw className="w-4 h-4 animate-spin" />
                  )}
                </p>
                <select
                  value={selectedModel}
                  onChange={(e) => handleModelChange(e.target.value)}
                  disabled={isLoading}
                  className="bg-white text-slate-900 border border-white/30 rounded-xl px-6 py-3 focus:outline-none focus:ring-2 focus:ring-blue-400 cursor-pointer hover:bg-blue-50 transition-all font-semibold shadow-lg disabled:opacity-50 disabled:cursor-not-allowed"
                >
                  <option value="randomforest">Random Forest</option>
                  <option value="xgboost">XGBoost</option>
                  <option value="cnnlstm">CNN-LSTM</option>
                </select>
                {!systemInitialized && (
                  <p className="text-xs text-orange-300 mt-2">
                    Initializing...
                  </p>
                )}
              </div>
            </div>
          </div>
        </div>

        {/* Threat Level */}
        <div className="bg-gradient-to-br from-white/10 to-white/5 backdrop-blur-xl rounded-3xl p-8 border border-white/20 shadow-2xl hover:shadow-blue-500/20 transition-all duration-300">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-6">
              <div
                className={`w-20 h-20 rounded-2xl ${getThreatColor(
                  trafficStats.threatLevel
                )} flex items-center justify-center shadow-2xl animate-pulse`}
              >
                <AlertCircle className="w-10 h-10 text-white" />
              </div>
              <div>
                <h3 className="text-2xl font-semibold text-blue-200/80">
                  Current Threat Level
                </h3>
                <p className="text-4xl font-bold text-white uppercase mt-2 tracking-wide">
                  {trafficStats.threatLevel}
                </p>
                <p className="text-sm text-blue-300 mt-2">
                  Using: {getModelDisplayName(selectedModel)}
                </p>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-8">
              <div className="text-center bg-white/5 rounded-2xl p-4 border border-white/10">
                <div className="bg-gradient-to-br from-blue-500 to-cyan-500 p-3 rounded-xl inline-block shadow-lg shadow-blue-500/30 mb-3">
                  <Activity className="w-8 h-8 text-white" />
                </div>
                <p className="text-sm text-blue-300 mb-1">Packets/sec</p>
                <p className="text-3xl font-bold text-white">
                  {trafficStats.packetsPerSec?.toLocaleString() || 0}
                </p>
              </div>
              <div className="text-center bg-white/5 rounded-2xl p-4 border border-white/10">
                <div className="bg-gradient-to-br from-green-500 to-emerald-500 p-3 rounded-xl inline-block shadow-lg shadow-green-500/30 mb-3">
                  <TrendingUp className="w-8 h-8 text-white" />
                </div>
                <p className="text-sm text-blue-300 mb-1">Bytes/sec</p>
                <p className="text-3xl font-bold text-white">
                  {((trafficStats.bytesPerSec || 0) / 1000).toFixed(0)}KB
                </p>
              </div>
              <div className="text-center bg-white/5 rounded-2xl p-4 border border-white/10">
                <div className="bg-gradient-to-br from-purple-500 to-pink-500 p-3 rounded-xl inline-block shadow-lg shadow-purple-500/30 mb-3">
                  <Users className="w-8 h-8 text-white" />
                </div>
                <p className="text-sm text-blue-300 mb-1">Active Devices</p>
                <p className="text-3xl font-bold text-white">
                  {trafficStats.activeDevices || 0}
                </p>
              </div>
            </div>
          </div>
        </div>

        {/* Metrics Grid */}
        <div className="grid grid-cols-5 gap-4">
          {metricsData.map((metric, idx) => {
            const Icon = metric.icon;
            const displayValue = typeof metric.value === 'number' 
              ? metric.value.toFixed(metric.unit === 'ms' ? 0 : 2)
              : '0.00';
            
            return (
              <div
                key={idx}
                className="bg-gradient-to-br from-white/10 to-white/5 backdrop-blur-xl rounded-2xl p-6 border border-white/20 shadow-xl hover:shadow-2xl hover:scale-105 transition-all duration-300 hover:border-white/40"
              >
                <div
                  className={`w-14 h-14 rounded-xl bg-gradient-to-br ${metric.color} flex items-center justify-center mb-4 shadow-lg`}
                >
                  <Icon className="w-7 h-7 text-white" />
                </div>
                <p className="text-sm text-blue-300 mb-1">{metric.label}</p>
                <p className="text-3xl font-bold text-white">
                  {displayValue}{metric.unit}
                </p>
              </div>
            );
          })}
        </div>

        {/* Alerts Panel */}
        <div className="bg-gradient-to-br from-white/10 to-white/5 backdrop-blur-xl rounded-3xl p-8 border border-white/20 shadow-2xl hover:shadow-red-500/10 transition-all duration-300">
          <h3 className="text-2xl font-semibold text-white mb-6 flex items-center gap-3">
            <div className="p-2 bg-gradient-to-br from-red-500 to-rose-500 rounded-xl shadow-lg shadow-red-500/30">
              <AlertCircle className="w-6 h-6 text-white" />
            </div>
            Recent Security Alerts
          </h3>

          {alerts.length === 0 ? (
            <div className="text-center py-16">
              <div className="inline-block p-4 bg-gradient-to-br from-green-500 to-emerald-500 rounded-2xl shadow-2xl shadow-green-500/30 mb-4">
                <CheckCircle className="w-16 h-16 text-white" />
              </div>
              <p className="text-blue-200 text-xl font-semibold">
                No threats detected - System operating normally
              </p>
            </div>
          ) : (
            <div className="space-y-3 max-h-96 overflow-y-auto pr-2">
              {alerts.map((alert) => (
                <div
                  key={alert.id}
                  className="bg-gradient-to-r from-white/10 to-white/5 border border-white/20 rounded-2xl p-5 hover:from-white/15 hover:to-white/10 transition-all duration-300 hover:shadow-lg hover:scale-[1.02]"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-4">
                      <div
                        className={`px-4 py-2 rounded-xl text-sm font-bold border ${getSeverityBadge(
                          alert.severity
                        )} shadow-lg`}
                      >
                        {alert.severity?.toUpperCase() || 'MEDIUM'}
                      </div>
                      <div>
                        <p className="text-white font-bold text-lg">
                          {alert.attackType || 'Unknown Attack'}
                        </p>
                        <p className="text-sm text-blue-300">
                          Target: {alert.device || 'Unknown Device'}
                        </p>
                      </div>
                    </div>
                    <div className="text-right">
                      <p className="text-white font-mono text-sm bg-white/10 px-3 py-1 rounded-lg">
                        {alert.sourceIP || 'N/A'}
                      </p>
                      <p className="text-xs text-green-300 mt-2">
                        Confidence: {((alert.confidence || 0) * 100).toFixed(1)}%
                      </p>
                      <p className="text-xs text-blue-400">
                        {alert.timestamp || 'N/A'}
                      </p>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Bottom Grid */}
        <div className="grid grid-cols-2 gap-6">
          {/* Attack Distribution */}
          <div className="bg-gradient-to-br from-white/10 to-white/5 backdrop-blur-xl rounded-3xl p-8 border border-white/20 shadow-2xl hover:shadow-purple-500/10 transition-all duration-300">
            <h3 className="text-2xl font-semibold text-white mb-6">
              Attack Type Distribution
            </h3>
            <div className="space-y-4">
              {Object.keys(distribution).length === 0 ? (
                <p className="text-blue-300 text-center py-8">
                  No attack data available yet
                </p>
              ) : (
                Object.entries(distribution).map(([type, count], idx) => {
                  const colors = [
                    {
                      bg: "from-red-500 to-rose-500",
                      shadow: "shadow-red-500/50",
                    },
                    {
                      bg: "from-orange-500 to-amber-500",
                      shadow: "shadow-orange-500/50",
                    },
                    {
                      bg: "from-yellow-500 to-yellow-600",
                      shadow: "shadow-yellow-500/50",
                    },
                    {
                      bg: "from-blue-500 to-cyan-500",
                      shadow: "shadow-blue-500/50",
                    },
                    {
                      bg: "from-purple-500 to-pink-500",
                      shadow: "shadow-purple-500/50",
                    },
                  ];
                  const color = colors[idx % colors.length];
                  const percentage =
                    total > 0 ? ((count / total) * 100).toFixed(1) : 0;

                  return (
                    <div
                      key={type}
                      className="bg-white/5 rounded-xl p-4 border border-white/10"
                    >
                      <div className="flex justify-between text-sm mb-3">
                        <span className="text-blue-200 font-semibold">
                          {type}
                        </span>
                        <span className="text-white font-bold">
                          {count} ({percentage}%)
                        </span>
                      </div>
                      <div className="w-full bg-white/10 rounded-full h-3 overflow-hidden shadow-inner">
                        <div
                          className={`bg-gradient-to-r ${color.bg} h-3 rounded-full transition-all duration-1000 shadow-lg ${color.shadow}`}
                          style={{ width: `${percentage}%` }}
                        />
                      </div>
                    </div>
                  );
                })
              )}
            </div>
          </div>

          {/* Protected Devices */}
          <div className="bg-gradient-to-br from-white/10 to-white/5 backdrop-blur-xl rounded-3xl p-8 border border-white/20 shadow-2xl hover:shadow-green-500/10 transition-all duration-300">
            <h3 className="text-2xl font-semibold text-white mb-6">
              Protected Medical Devices
            </h3>
            <div className="space-y-3">
              {devices.length === 0 ? (
                <p className="text-blue-300 text-center py-8">
                  Loading device data...
                </p>
              ) : (
                devices.map((device, idx) => (
                  <div
                    key={idx}
                    className="flex items-center justify-between bg-gradient-to-r from-white/10 to-white/5 rounded-xl p-5 border border-white/10 hover:from-white/15 hover:to-white/10 transition-all duration-300 hover:shadow-lg hover:scale-[1.02]"
                  >
                    <div className="flex items-center gap-4">
                      {device.status === "secure" ? (
                        <div className="p-2 bg-gradient-to-br from-green-500 to-emerald-500 rounded-xl shadow-lg shadow-green-500/30">
                          <CheckCircle className="w-6 h-6 text-white" />
                        </div>
                      ) : (
                        <div className="p-2 bg-gradient-to-br from-orange-500 to-amber-500 rounded-xl shadow-lg shadow-orange-500/30">
                          <AlertCircle className="w-6 h-6 text-white" />
                        </div>
                      )}
                      <span className="text-white font-semibold text-lg">
                        {device.name}
                      </span>
                    </div>
                    <div className="text-right">
                      <span className="text-blue-200 text-sm font-semibold">
                        {device.count} devices
                      </span>
                      {device.threats > 0 && (
                        <span className="ml-2 text-xs text-red-400 bg-red-500/20 px-2 py-1 rounded-lg">
                          ({device.threats} threats)
                        </span>
                      )}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;