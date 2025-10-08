import { useEffect, useRef, useCallback } from 'react';
import { useDetectionStore } from '../stores/detection.store';
import { WebSocketEvent } from '@argos/shared';

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL || 'ws://localhost:8000';

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  const reconnectAttempts = useRef(0);
  const maxReconnectAttempts = 5;

  const {
    isConnected,
    setConnected,
    setStreaming,
    updateDetections,
    updateConfig,
    selectedCamera,
    setAvailableCameras,
    setCamerasLoading
  } = useDetectionStore();

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      return;
    }

    try {
      const ws = new WebSocket(`${BACKEND_URL}/ws`);
      wsRef.current = ws;

      ws.onopen = () => {
        console.log('🔗 WebSocket conectado');
        setConnected(true);
        reconnectAttempts.current = 0;

        // Request initial config
        ws.send(JSON.stringify({ type: 'get_config' }));
      };

      ws.onmessage = (event) => {
        try {
          const data: WebSocketEvent = JSON.parse(event.data);

          switch (data.type) {
            case 'objects':
              updateDetections(data);
              break;
            case 'status':
              setStreaming(data.status === 'running');
              break;
            case 'config':
              if (data.config) {
                updateConfig(data.config);
              }
              break;
            default:
              console.log('📨 Evento WebSocket desconhecido:', data);
          }
        } catch (error) {
          console.error('❌ Erro ao processar mensagem WebSocket:', error);
        }
      };

      ws.onclose = () => {
        console.log('🔌 WebSocket desconectado');
        setConnected(false);
        setStreaming(false);

        // Attempt to reconnect
        if (reconnectAttempts.current < maxReconnectAttempts) {
          const delay = Math.min(1000 * Math.pow(2, reconnectAttempts.current), 10000);
          console.log(`🔄 Tentando reconectar em ${delay}ms... (tentativa ${reconnectAttempts.current + 1})`);

          reconnectTimeoutRef.current = setTimeout(() => {
            reconnectAttempts.current++;
            connect();
          }, delay);
        } else {
          console.error('❌ Máximo de tentativas de reconexão atingido');
        }
      };

      ws.onerror = (error) => {
        console.error('❌ Erro WebSocket:', error);
        setConnected(false);
      };

    } catch (error) {
      console.error('❌ Erro ao conectar WebSocket:', error);
      setConnected(false);
    }
  }, [setConnected, setStreaming, updateDetections, updateConfig]);

  const disconnect = useCallback(() => {
    if (reconnectTimeoutRef.current) {
      clearTimeout(reconnectTimeoutRef.current);
      reconnectTimeoutRef.current = null;
    }

    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }

    setConnected(false);
    setStreaming(false);
  }, [setConnected, setStreaming]);

  const sendMessage = useCallback((message: any) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(message));
    } else {
      console.warn('⚠️ WebSocket não está conectado');
    }
  }, []);

  const startDetection = useCallback(() => {
    sendMessage({ type: 'start_detection', camera_index: selectedCamera });
  }, [sendMessage, selectedCamera]);

  const stopDetection = useCallback(() => {
    sendMessage({ type: 'stop_detection' });
  }, [sendMessage]);

  const switchCamera = useCallback(() => {
    // Stop current detection and restart with new camera
    sendMessage({ type: 'stop_detection' });
    setTimeout(() => {
      sendMessage({ type: 'start_detection', camera_index: selectedCamera });
    }, 500); // Small delay to ensure camera is stopped
  }, [sendMessage, selectedCamera]);

  const updateDetectionConfig = useCallback((config: any) => {
    sendMessage({ type: 'update_config', config });
  }, [sendMessage]);

  const fetchAvailableCameras = useCallback(async () => {
    try {
      setCamerasLoading(true);
      const response = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000'}/api/cameras`);
      const data = await response.json();
      setAvailableCameras(data.cameras || []);
    } catch (error) {
      console.error('❌ Erro ao buscar câmeras:', error);
      setAvailableCameras([]);
    } finally {
      setCamerasLoading(false);
    }
  }, [setAvailableCameras, setCamerasLoading]);

  useEffect(() => {
    connect();
    fetchAvailableCameras();

    return () => {
      disconnect();
    };
  }, [connect, disconnect, fetchAvailableCameras]);

  return {
    isConnected,
    connect,
    disconnect,
    sendMessage,
    startDetection,
    stopDetection,
    updateDetectionConfig,
    fetchAvailableCameras,
    switchCamera
  };
}
