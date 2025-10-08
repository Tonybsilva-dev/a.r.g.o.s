'use client';

import { useState, useEffect } from 'react';
import { useDetectionStore } from '../stores/detection.store';
import { useWebSocket } from '../hooks/useWebSocket';
import { DetectionConfig } from '@argos/shared';

interface DetectionControlsProps {
  className?: string;
}

export function DetectionControls({ className = '' }: DetectionControlsProps) {
  const { config, isStreaming, stats, selectedCamera, availableCameras, camerasLoading } = useDetectionStore();
  const { startDetection, stopDetection, updateDetectionConfig, fetchAvailableCameras, switchCamera } = useWebSocket();

  const [localConfig, setLocalConfig] = useState<Partial<DetectionConfig>>(config);

  // Sync local config with store config
  useEffect(() => {
    setLocalConfig(config);
  }, [config]);

  const handleConfigChange = (key: keyof DetectionConfig, value: any) => {
    const newConfig = { ...localConfig, [key]: value };
    setLocalConfig(newConfig);
    updateDetectionConfig(newConfig);
  };

  const handleStartStop = () => {
    if (isStreaming) {
      stopDetection();
    } else {
      startDetection();
    }
  };

  return (
    <div className={`bg-white dark:bg-gray-800 rounded-lg shadow-lg p-6 ${className}`}>
      <h3 className="text-lg font-semibold text-gray-900 dark:text-white mb-4">
        Controles de Detecção
      </h3>

      {/* Camera Selection */}
      <div className="mb-4">
        <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
          Selecionar Câmera
        </label>
        <div className="flex gap-2">
          <select
            value={selectedCamera}
            onChange={(e) => {
              const cameraIndex = parseInt(e.target.value);
              useDetectionStore.getState().setSelectedCamera(cameraIndex);
              // If detection is running, switch camera immediately
              if (isStreaming) {
                switchCamera();
              }
            }}
            className="flex-1 p-2 border border-gray-300 dark:border-gray-600 rounded-md bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
            disabled={camerasLoading}
          >
            {availableCameras.map((camera) => (
              <option key={camera.index} value={camera.index}>
                {camera.name} - {camera.resolution}
              </option>
            ))}
          </select>
          <button
            onClick={fetchAvailableCameras}
            disabled={camerasLoading}
            className="px-3 py-2 bg-gray-500 hover:bg-gray-600 text-white rounded-md text-sm disabled:opacity-50"
          >
            {camerasLoading ? '🔄' : '🔄'}
          </button>
        </div>
        {availableCameras.length === 0 && !camerasLoading && (
          <p className="text-sm text-red-500 mt-1">Nenhuma câmera encontrada</p>
        )}
      </div>

      {/* Start/Stop Button */}
      <div className="mb-6">
        <button
          onClick={handleStartStop}
          className={`w-full py-3 px-4 rounded-lg font-medium transition-colors ${isStreaming
            ? 'bg-red-500 hover:bg-red-600 text-white'
            : 'bg-argos-primary hover:bg-argos-secondary text-white'
            }`}
        >
          {isStreaming ? '🛑 Parar Detecção' : '▶️ Iniciar Detecção'}
        </button>
      </div>

      {/* Configuration Controls */}
      <div className="space-y-4">
        <div>
          <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
            Modo de Detecção
          </label>
          <select
            value={localConfig.detectionMode || 'balanced'}
            onChange={(e) => handleConfigChange('detectionMode', e.target.value)}
            className="w-full p-2 border border-gray-300 dark:border-gray-600 rounded-md bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
          >
            <option value="fast">Rápido</option>
            <option value="balanced">Equilibrado</option>
            <option value="accurate">Preciso</option>
          </select>
        </div>

        <div>
          <label className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
            Confiança Mínima: {Math.round((localConfig.min_confidence || 0.5) * 100)}%
          </label>
          <input
            type="range"
            min="0.1"
            max="1"
            step="0.1"
            value={localConfig.min_confidence || 0.5}
            onChange={(e) => handleConfigChange('min_confidence', parseFloat(e.target.value))}
            className="w-full"
          />
        </div>

        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="flex items-center">
              <input
                type="checkbox"
                checked={localConfig.face_detection_enabled || false}
                onChange={(e) => handleConfigChange('face_detection_enabled', e.target.checked)}
                className="mr-2"
              />
              <span className="text-sm text-gray-700 dark:text-gray-300">Detecção Facial</span>
            </label>
          </div>

          <div>
            <label className="flex items-center">
              <input
                type="checkbox"
                checked={localConfig.object_detection_enabled || false}
                onChange={(e) => handleConfigChange('object_detection_enabled', e.target.checked)}
                className="mr-2"
              />
              <span className="text-sm text-gray-700 dark:text-gray-300">Detecção de Objetos</span>
            </label>
          </div>

          <div>
            <label className="flex items-center">
              <input
                type="checkbox"
                checked={localConfig.tracking_enabled || false}
                onChange={(e) => handleConfigChange('tracking_enabled', e.target.checked)}
                className="mr-2"
              />
              <span className="text-sm text-gray-700 dark:text-gray-300">Tracking</span>
            </label>
          </div>

          <div>
            <label className="flex items-center">
              <input
                type="checkbox"
                checked={localConfig.recognition_enabled || false}
                onChange={(e) => handleConfigChange('recognition_enabled', e.target.checked)}
                className="mr-2"
              />
              <span className="text-sm text-gray-700 dark:text-gray-300">Reconhecimento</span>
            </label>
          </div>
        </div>
      </div>

      {/* Statistics */}
      <div className="mt-6 pt-4 border-t border-gray-200 dark:border-gray-700">
        <h4 className="text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
          Estatísticas
        </h4>
        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <span className="text-gray-500 dark:text-gray-400">Frames:</span>
            <span className="ml-2 font-medium text-gray-900 dark:text-white">
              {stats.totalFrames.toLocaleString()}
            </span>
          </div>
          <div>
            <span className="text-gray-500 dark:text-gray-400">Detecções:</span>
            <span className="ml-2 font-medium text-gray-900 dark:text-white">
              {stats.totalDetections.toLocaleString()}
            </span>
          </div>
          <div>
            <span className="text-gray-500 dark:text-gray-400">FPS:</span>
            <span className="ml-2 font-medium text-gray-900 dark:text-white">
              {stats.fps.toFixed(1)}
            </span>
          </div>
          <div>
            <span className="text-gray-500 dark:text-gray-400">Uptime:</span>
            <span className="ml-2 font-medium text-gray-900 dark:text-white">
              {Math.floor(stats.uptime / 60)}m {Math.floor(stats.uptime % 60)}s
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}
