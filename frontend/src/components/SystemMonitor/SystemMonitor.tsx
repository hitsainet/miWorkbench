/**
 * System Monitor Page
 *
 * Main page component for system and GPU monitoring dashboard.
 * Displays real-time metrics with auto-refresh.
 */

import { useEffect, useState, useMemo } from 'react';
import { Activity, Settings } from 'lucide-react';
import { useSystemMonitorStore } from '../../stores/systemMonitorStore';
import { useSystemMetricsWatchdog } from '../../hooks/useSystemMetricsWatchdog';
import { useHistoricalData } from '../../hooks/useHistoricalData';
import { useSystemMonitorWebSocket } from '../../hooks/useSystemMonitorWebSocket';
import { UtilizationChart } from './UtilizationChart';
import { MemoryUsageChart } from './MemoryUsageChart';
import { GPUSelector } from './GPUSelector';
import { ViewModeToggle } from './ViewModeToggle';
import { GPUCard } from './GPUCard';
import { SettingsModal } from './SettingsModal';
import { LoadingSkeleton } from './LoadingSkeleton';
import { ErrorBanner } from './ErrorBanner';
import { MetricWarning } from './MetricWarning';
import { ActiveOperationsSection } from './ActiveOperationsSection';
import { GpuOccupancySection } from './GpuOccupancySection';
import { FailedOperationsSection } from './FailedOperationsSection';

export function SystemMonitor() {
  const {
    gpuAvailable,
    gpuList,
    gpuMetrics,
    gpuInfo,
    gpuProcesses,
    allGpuMetrics,
    allGpuInfo,
    systemMetrics,
    diskUsage,
    selectedGPU,
    updateInterval,
    viewMode,
    loading,
    error,
    errorType,
    isPolling,
    isConnected,
    fetchGPUList,
    fetchAllGpuMetrics,
    setSelectedGPU,
    setUpdateInterval,
    setViewMode,
    clearError,
    retryConnection,
  } = useSystemMonitorStore();

  // Settings modal state
  const [showSettings, setShowSettings] = useState(false);

  // Initialize historical data hook - fixed to 1 hour
  const {
    data: historicalData,
    addDataPoint,
  } = useHistoricalData({ maxDataPoints: 1800 }); // 1h at the 2s metric cadence

  // Get GPU IDs for WebSocket subscription
  const gpuIds = useMemo(() => {
    if (!gpuList) return [];
    return gpuList.gpus.map(gpu => gpu.gpu_id);
  }, [gpuList]);

  // Subscribe to system monitoring WebSocket channels
  useSystemMonitorWebSocket(gpuIds);

  // Fetch GPU list on mount
  useEffect(() => {
    fetchGPUList();
  }, [fetchGPUList]);

  // Fetch all GPU metrics when in comparison mode
  useEffect(() => {
    if (viewMode === 'compare' && gpuAvailable) {
      fetchAllGpuMetrics();
      // Set up periodic refresh for comparison view
      const intervalId = setInterval(() => {
        fetchAllGpuMetrics();
      }, updateInterval);
      return () => clearInterval(intervalId);
    }
    return undefined;
  }, [viewMode, gpuAvailable, fetchAllGpuMetrics, updateInterval]);

  // Staleness watchdog — shared with the global header via one hook, so the
  // two cannot drift. It previously lived here only, which meant it healed the
  // Monitor page (the one page still receiving WebSocket metrics) and not the
  // header on every other page.
  useSystemMetricsWatchdog(updateInterval);

  // Update historical data when new metrics arrive
  useEffect(() => {
    if (gpuMetrics && systemMetrics) {
      addDataPoint({
        gpu_utilization: gpuMetrics.utilization.gpu,
        cpu_utilization: systemMetrics.cpu.percent,
        gpu_memory_used_gb: gpuMetrics.memory.used_gb,
        ram_used_gb: systemMetrics.ram.used_gb,
        gpu_temperature: gpuMetrics.temperature,
      });
    }
  }, [gpuMetrics, systemMetrics, addDataPoint]);

  if (loading && !systemMetrics) {
    return <LoadingSkeleton />;
  }

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 animate-in fade-in duration-500">
      <div className="px-6 py-8 space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            <Activity className="w-8 h-8 text-emerald-400" />
            <div>
              <h1 className="text-2xl font-bold text-slate-900 dark:text-slate-100">System Monitor</h1>
              <p className="text-sm text-slate-600 dark:text-slate-400">
                Real-time GPU and system resource monitoring
              </p>
            </div>
          </div>
          <div className="flex items-center gap-4">
            {isPolling && (
              <div className="flex items-center gap-2 text-sm text-emerald-400">
                <div className="w-2 h-2 bg-emerald-400 rounded-full animate-pulse"></div>
                <span>Live</span>
              </div>
            )}
            <button
              onClick={() => setShowSettings(true)}
              className="p-2 rounded-control border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors"
              aria-label="Settings"
              title="Configure system monitor settings"
            >
              <Settings className="w-5 h-5 text-slate-600 dark:text-slate-400" />
            </button>
          </div>
        </div>

        {/* Error Banner */}
        {error && errorType && (
          <ErrorBanner
            type={errorType}
            message={error}
            isRetrying={loading}
            onRetry={retryConnection}
            onDismiss={!isConnected ? undefined : clearError}
          />
        )}

      {/* Main Layout: System Resources (Left) + GPU Information (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* LEFT COLUMN: System Resources */}
        {systemMetrics && (
          <div className="space-y-4">
            <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">System Resources</h2>

            {/* CPU */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">CPU Utilization</div>
              <div className="text-3xl font-bold text-slate-900 dark:text-slate-100 mb-1">
                {systemMetrics.cpu.percent.toFixed(1)}%
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mb-2">{systemMetrics.cpu.count} cores (max {systemMetrics.cpu.count * 100}%)</div>
              <div className="w-full bg-slate-100 dark:bg-slate-800 rounded-full h-2">
                <div
                  className="bg-purple-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${Math.min((systemMetrics.cpu.percent / (systemMetrics.cpu.count * 100)) * 100, 100)}%` }}
                ></div>
              </div>
            </div>

            {/* RAM */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">RAM Usage</div>
              <div className="text-3xl font-bold text-slate-900 dark:text-slate-100 mb-1">
                {systemMetrics.ram.used_percent.toFixed(1)}%
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mb-2">
                {systemMetrics.ram.used_gb.toFixed(1)} / {systemMetrics.ram.total_gb.toFixed(1)} GB
              </div>
              <div className="w-full bg-slate-100 dark:bg-slate-800 rounded-full h-2">
                <div
                  className="bg-cyan-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${Math.min(systemMetrics.ram.used_percent, 100)}%` }}
                ></div>
              </div>
            </div>

            {/* Swap */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">Swap Usage</div>
              <div className="text-3xl font-bold text-slate-900 dark:text-slate-100 mb-1">
                {systemMetrics.swap.used_percent.toFixed(1)}%
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mb-2">
                {systemMetrics.swap.used_gb.toFixed(1)} / {systemMetrics.swap.total_gb.toFixed(1)} GB
              </div>
              <div className="w-full bg-slate-100 dark:bg-slate-800 rounded-full h-2">
                <div
                  className="bg-orange-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${Math.min(systemMetrics.swap.used_percent, 100)}%` }}
                ></div>
              </div>
            </div>

            {/* Disk Usage */}
            {diskUsage && diskUsage.length > 0 && diskUsage.map((disk) => (
              <div key={disk.mount_point} className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
                <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">{disk.mount_point}</div>
                <div className="text-3xl font-bold text-slate-900 dark:text-slate-100 mb-1">{disk.percent.toFixed(1)}%</div>
                <div className="text-xs text-slate-600 dark:text-slate-400 mb-2">
                  {disk.used_gb.toFixed(1)} / {disk.total_gb.toFixed(1)} GB
                </div>
                <div className="w-full bg-slate-100 dark:bg-slate-800 rounded-full h-2">
                  <div
                    className="bg-indigo-500 h-2 rounded-full transition-all duration-300"
                    style={{ width: `${Math.min(disk.percent, 100)}%` }}
                  ></div>
                </div>
              </div>
            ))}

            {/* Disk I/O */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">Disk I/O</div>
              <div className="text-sm text-slate-900 dark:text-slate-100">
                <div className="flex justify-between mb-1">
                  <span className="text-slate-600 dark:text-slate-400">Read:</span>
                  <span>{systemMetrics.disk_io.read_mb.toFixed(0)} MB</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-600 dark:text-slate-400">Write:</span>
                  <span>{systemMetrics.disk_io.write_mb.toFixed(0)} MB</span>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* RIGHT COLUMN: GPU Information */}
        {gpuAvailable && (
          <div className="space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">
                {viewMode === 'compare' ? 'GPU Comparison' : 'GPU Information'}
              </h2>
              <div className="flex items-center gap-2">
                {gpuList && viewMode === 'single' && gpuList.gpus.length > 0 && (
                  <GPUSelector
                    gpus={gpuList.gpus}
                    // Nothing chosen yet means the first LISTED card, which is
                    // also what the store shows — never a hard-coded 0.
                    selected={selectedGPU ?? gpuList.gpus[0].gpu_id}
                    onChange={setSelectedGPU}
                  />
                )}
                {gpuList && gpuList.gpus.length > 1 && (
                  <ViewModeToggle mode={viewMode} onChange={setViewMode} />
                )}
              </div>
            </div>

            {/* Compare Mode: Stacked GPU Cards */}
            {viewMode === 'compare' && gpuList && (
              <div className="space-y-4">
                {gpuList.gpus.map((gpu) => (
                  <GPUCard
                    key={gpu.gpu_id}
                    gpuId={gpu.gpu_id}
                    metrics={allGpuMetrics[gpu.gpu_id] || null}
                    info={allGpuInfo[gpu.gpu_id] || gpu}
                  />
                ))}
              </div>
            )}

            {/* Single Mode: Detailed GPU View */}
            {viewMode === 'single' && gpuMetrics && gpuInfo && (
              <>

            {/* Critical Warnings */}
            {(gpuMetrics.temperature > 85 || gpuMetrics.memory.used_percent > 95 || gpuMetrics.utilization.gpu > 95) && (
              <div className="flex flex-wrap gap-3">
                <MetricWarning type="temperature" value={gpuMetrics.temperature} />
                <MetricWarning type="memory" value={gpuMetrics.memory.used_percent} />
                <MetricWarning type="utilization" value={gpuMetrics.utilization.gpu} />
              </div>
            )}

            {/* GPU Utilization */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">GPU Utilization</div>
              <div className="text-3xl font-bold text-slate-900 dark:text-slate-100 mb-3">
                {gpuMetrics.utilization.gpu.toFixed(1)}%
              </div>
              <div className="w-full bg-slate-100 dark:bg-slate-800 rounded-full h-2">
                <div
                  className="bg-emerald-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${Math.min(gpuMetrics.utilization.gpu, 100)}%` }}
                ></div>
              </div>
            </div>

            {/* GPU Memory */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">GPU Memory</div>
              <div className="text-3xl font-bold text-slate-900 dark:text-slate-100 mb-1">
                {gpuMetrics.memory.used_percent.toFixed(1)}%
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mb-2">
                {gpuMetrics.memory.used_gb.toFixed(2)} / {gpuMetrics.memory.total_gb.toFixed(2)} GB
              </div>
              <div className="w-full bg-slate-100 dark:bg-slate-800 rounded-full h-2">
                <div
                  className="bg-blue-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${Math.min(gpuMetrics.memory.used_percent, 100)}%` }}
                ></div>
              </div>
            </div>

            {/* GPU Temperature */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">Temperature</div>
              <div className="text-3xl font-bold text-slate-900 dark:text-slate-100 mb-3">
                {gpuMetrics.temperature}°C
              </div>
              <div className="w-full bg-slate-100 dark:bg-slate-800 rounded-full h-2">
                <div
                  className={`h-2 rounded-full transition-all duration-300 ${
                    gpuMetrics.temperature > 80
                      ? 'bg-red-500'
                      : gpuMetrics.temperature > 60
                      ? 'bg-yellow-500'
                      : 'bg-green-500'
                  }`}
                  style={{ width: `${Math.min((gpuMetrics.temperature / 100) * 100, 100)}%` }}
                ></div>
              </div>
            </div>

            {/* GPU Power */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="text-sm text-slate-600 dark:text-slate-400 mb-2">Power Usage</div>
              <div className="text-3xl font-bold text-slate-900 dark:text-slate-100 mb-1">
                {gpuMetrics.power.usage_percent.toFixed(1)}%
              </div>
              <div className="text-xs text-slate-600 dark:text-slate-400 mb-2">
                {gpuMetrics.power.usage.toFixed(1)} / {gpuMetrics.power.limit.toFixed(0)} W
              </div>
              <div className="w-full bg-slate-100 dark:bg-slate-800 rounded-full h-2">
                <div
                  className="bg-yellow-500 h-2 rounded-full transition-all duration-300"
                  style={{ width: `${Math.min(gpuMetrics.power.usage_percent, 100)}%` }}
                ></div>
              </div>
            </div>

            {/* GPU Device Info */}
            <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
              <div className="grid grid-cols-2 gap-4 text-sm">
                <div>
                  <div className="text-slate-600 dark:text-slate-400">Device</div>
                  <div className="text-slate-900 dark:text-slate-100 font-medium">{gpuInfo.name}</div>
                </div>
                <div>
                  <div className="text-slate-600 dark:text-slate-400">Driver</div>
                  <div className="text-slate-900 dark:text-slate-100 font-medium">{gpuInfo.driver_version}</div>
                </div>
                <div>
                  <div className="text-slate-600 dark:text-slate-400">CUDA</div>
                  <div className="text-slate-900 dark:text-slate-100 font-medium">{gpuInfo.cuda_version}</div>
                </div>
                <div>
                  <div className="text-slate-600 dark:text-slate-400">Memory</div>
                  <div className="text-slate-900 dark:text-slate-100 font-medium">{gpuInfo.total_memory_gb} GB</div>
                </div>
              </div>
            </div>
              </>
            )}

            {/* No GPU metrics available yet */}
            {viewMode === 'single' && !gpuMetrics && (
              <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
                <div className="text-slate-600 dark:text-slate-400 text-center">
                  Loading GPU metrics...
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* GPU Processes - Full Width */}
      {gpuAvailable && gpuMetrics && gpuInfo && viewMode === 'single' && gpuProcesses && gpuProcesses.length > 0 && (
        <div className="bg-white dark:bg-slate-900 rounded-card p-4 border border-slate-200 dark:border-slate-800">
          <h3 className="text-lg font-semibold text-slate-900 dark:text-slate-100 mb-3">
            GPU Processes ({gpuProcesses.length} active)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-slate-600 dark:text-slate-400 border-b border-slate-200 dark:border-slate-800">
                <tr>
                  <th className="text-left py-2 px-2">PID</th>
                  <th className="text-left py-2 px-2">Process</th>
                  <th className="text-right py-2 px-2">GPU Memory</th>
                </tr>
              </thead>
              <tbody className="text-slate-900 dark:text-slate-100">
                {gpuProcesses.slice(0, 10).map((proc) => (
                  <tr key={proc.pid} className="border-b border-slate-200 dark:border-slate-800/50">
                    <td className="py-2 px-2">{proc.pid}</td>
                    <td className="py-2 px-2 font-mono text-xs">{proc.process_name}</td>
                    <td className="py-2 px-2 text-right">{proc.gpu_memory_used_mb.toFixed(0)} MB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}


      {/* Historical Trends - Full Width */}
      {gpuAvailable && gpuMetrics && gpuInfo && viewMode === 'single' && (
        <div className="space-y-4">
          <h2 className="text-lg font-semibold text-slate-900 dark:text-slate-100">Historical Trends (Last Hour)</h2>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <UtilizationChart data={historicalData} />
            <MemoryUsageChart data={historicalData} />
          </div>
        </div>
      )}

      {/* Task Queue Operations */}
      <div className="space-y-6">
        <GpuOccupancySection />
        <ActiveOperationsSection />
        <FailedOperationsSection />
      </div>

      </div>

      {/* Settings Modal */}
      <SettingsModal
        isOpen={showSettings}
        onClose={() => setShowSettings(false)}
        updateInterval={updateInterval}
        onUpdateIntervalChange={setUpdateInterval}
      />
    </div>
  );
}
