import { create } from 'zustand';
import { DetectedObject, DetectionConfig, WebSocketEvent } from '@argos/shared';

interface Camera {
  index: number;
  name: string;
  resolution: string;
  fps: number;
  available: boolean;
}

interface DetectionState {
  // Connection state
  isConnected: boolean;
  isStreaming: boolean;

  // Detection data
  detections: DetectedObject[];
  frameId: number;
  lastUpdate: number;

  // Configuration
  config: DetectionConfig;
  selectedCamera: number;

  // Cameras
  availableCameras: Camera[];
  camerasLoading: boolean;

  // Statistics
  stats: {
    totalFrames: number;
    totalDetections: number;
    fps: number;
    uptime: number;
  };

  // Actions
  setConnected: (connected: boolean) => void;
  setStreaming: (streaming: boolean) => void;
  updateDetections: (event: WebSocketEvent) => void;
  updateConfig: (config: Partial<DetectionConfig>) => void;
  resetStats: () => void;
  setSelectedCamera: (cameraIndex: number) => void;
  setAvailableCameras: (cameras: Camera[]) => void;
  setCamerasLoading: (loading: boolean) => void;
}

const defaultConfig: DetectionConfig = {
  min_confidence: 0.5,
  iou_threshold: 0.4,
  face_detection_enabled: true,
  object_detection_enabled: true,
  tracking_enabled: true,
  recognition_enabled: false,
  camera_resolution: { width: 640, height: 480 },
  detectionMode: 'balanced'
};

export const useDetectionStore = create<DetectionState>((set, get) => ({
  // Initial state
  isConnected: false,
  isStreaming: false,
  detections: [],
  frameId: 0,
  lastUpdate: 0,
  config: defaultConfig,
  selectedCamera: 0,
  availableCameras: [],
  camerasLoading: false,
  stats: {
    totalFrames: 0,
    totalDetections: 0,
    fps: 0,
    uptime: 0,
    startTime: Date.now()
  },

  // Actions
  setConnected: (connected) => set({ isConnected: connected }),

  setStreaming: (streaming) => set({ isStreaming: streaming }),

  updateDetections: (event) => {
    // O backend envia campos no formato: frame_id, timestamp, objects[].
    // Cada objeto possui: confidence, bounding_box { x, y, width, height }, track_id.
    // Aqui mapeamos para o formato esperado pelo frontend/shared:
    // conf, box [x,y,width,height], trackId, frameId, ts
    const state = get();
    const e: any = event as any;
    const now = Date.now();
    
    const mappedDetections: DetectedObject[] = (e.objects || []).map((obj: any) => {
      const bb = obj.bounding_box || {};
      return {
        id: obj.id,
        class_name: obj.class_name,
        conf: typeof obj.confidence === 'number' ? obj.confidence : 0,
        box: [bb.x ?? 0, bb.y ?? 0, bb.width ?? 0, bb.height ?? 0],
        name: obj.name,
        trackId: obj.track_id,
      } as DetectedObject;
    });

    // Calculate FPS based on time difference
    const timeDiff = now - state.lastUpdate;
    const fps = timeDiff > 0 ? 1000 / timeDiff : 0;
    
    // Only update if there's a significant change or enough time has passed
    const shouldUpdate = mappedDetections.length !== state.detections.length || 
                        timeDiff > 100 || // Update at least every 100ms
                        mappedDetections.some((det, i) => 
                          !state.detections[i] || 
                          det.id !== state.detections[i].id ||
                          det.conf !== state.detections[i].conf
                        );

    if (shouldUpdate) {
      set({
        detections: mappedDetections,
        frameId: typeof e.frame_id === 'number' ? e.frame_id : state.frameId,
        lastUpdate: now,
        stats: {
          ...state.stats,
          totalFrames: state.stats.totalFrames + 1,
          totalDetections: state.stats.totalDetections + (mappedDetections.length || 0),
          fps: Math.round(fps * 10) / 10, // Round to 1 decimal place
          uptime: Math.floor((now - state.stats.startTime) / 1000) // Calculate uptime in seconds
        },
      });
    }
  },

  updateConfig: (newConfig) => {
    set((state) => ({
      config: { ...state.config, ...newConfig }
    }));
  },

  resetStats: () => {
    set({
      stats: {
        totalFrames: 0,
        totalDetections: 0,
        fps: 0,
        uptime: 0
      }
    });
  },

  setSelectedCamera: (cameraIndex) => {
    set({ selectedCamera: cameraIndex });
  },

  setAvailableCameras: (cameras) => {
    set({ availableCameras: cameras });
  },

  setCamerasLoading: (loading) => {
    set({ camerasLoading: loading });
  }
}));
