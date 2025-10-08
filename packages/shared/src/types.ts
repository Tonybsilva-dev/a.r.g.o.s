/**
 * Core types for A.R.G.O.S detection and recognition system
 * Shared between frontend and backend (via Pydantic schemas)
 */

/**
 * Bounding box coordinates for detected objects
 */
export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Detected object with confidence and optional tracking
 */
export interface DetectedObject {
  id: string;
  class_name: string; // Using class_name to avoid TS keyword collision; will map to 'class' in JSON
  conf: number; // Confidence score (0-1)
  box: [number, number, number, number]; // [x,y,width,height]
  name?: string; // For facial recognition
  trackId?: number; // For object tracking
}

/**
 * WebSocket event types for real-time communication
 */
export interface WebSocketEvent {
  type: 'objects' | 'status' | 'config';
  frameId?: number;
  ts: number; // Timestamp
  objects?: DetectedObject[];
  status?: 'running' | 'paused';
  config?: DetectionConfig;
}

/**
 * Detection configuration options
 */
export interface DetectionConfig {
  min_confidence: number;
  iou_threshold: number;
  face_detection_enabled: boolean;
  object_detection_enabled: boolean;
  tracking_enabled: boolean;
  recognition_enabled: boolean;
  camera_resolution: {
    width: number;
    height: number;
  };
  detectionMode: 'fast' | 'balanced' | 'accurate';
}

/**
 * Camera service status
 */
export interface CameraStatus {
  isRunning: boolean;
  fps: number;
  resolution: {
    width: number;
    height: number;
  };
  detectionMode: 'fast' | 'balanced' | 'accurate';
}

/**
 * API response types
 */
export interface ApiResponse<T = unknown> {
  success: boolean;
  data?: T;
  error?: string;
  timestamp: number;
}

/**
 * Health check response
 */
export interface HealthResponse {
  status: 'healthy' | 'unhealthy';
  version: string;
  uptime: number;
  services: {
    camera: boolean;
    detection: boolean;
    websocket: boolean;
  };
}
