"""
A.R.G.O.S REST API Endpoints
FastAPI application for object detection and recognition
"""

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import time
import cv2
import numpy as np
from typing import Dict, Any, List
import asyncio
import json
from collections import deque

# Import our modules
from detector.camera_service import CameraService, CameraConfig
from detector.faces import FaceDetector, FaceDetectionConfig
from detector.objects_yolo import YOLODetector, YOLOConfig
from detector.recognition import FaceRecognitionService, RecognitionConfig
from detector.recognition import ObjectTracker, TrackingConfig
from detector.config_manager import get_config_manager, DetectionConfig
from detector.stats_monitor import get_stats_monitor

# Import schemas
from schemas import (
    DetectionConfig as DetectionConfigSchema,
    DetectedObject,
    WebSocketEvent,
    BoundingBox,
)

app = FastAPI(
    title="A.R.G.O.S API",
    description="Advanced Real-time Generic Object Surveillance API",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware for frontend communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],  # Frontend URLs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global services
camera_service: CameraService = None
face_detector: FaceDetector = None
yolo_detector: YOLODetector = None
recognition_service: FaceRecognitionService = None
tracking_service: ObjectTracker = None

# Frame counter for skip logic
frame_counter = 0

# ConfigManager instance
config_manager = get_config_manager()

# StatsMonitor instance
stats_monitor = get_stats_monitor()


# WebSocket connection manager
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except:
                # Remove disconnected clients
                self.active_connections.remove(connection)


manager = ConnectionManager()

# Detection configuration
current_config = {
    "min_confidence": 0.3,  # Reduzido para detectar mais objetos
    "iou_threshold": 0.4,
    "face_detection_enabled": True,
    "object_detection_enabled": True,
    "tracking_enabled": True,
    "recognition_enabled": False,
    "camera_resolution": (640, 480),
    "detectionMode": "fast",  # Mudado para modo rápido
    "debug_mode": True,  # Novo: modo debug
    "skip_frames": 2,  # Novo: processar apenas 1 a cada 3 frames
}


@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "A.R.G.O.S API is running", "version": "0.1.0"}


@app.get("/health")
async def health_check():
    """Health check endpoint with detailed system status"""
    import psutil
    import time

    # Calculate uptime
    start_time = getattr(health_check, "start_time", time.time())
    if not hasattr(health_check, "start_time"):
        health_check.start_time = start_time

    uptime_seconds = time.time() - start_time

    # Get system metrics
    cpu_percent = psutil.cpu_percent(interval=0.1)
    memory = psutil.virtual_memory()

    # Check service status
    services_status = {
        "camera": camera_service is not None and camera_service.is_running,
        "detection": face_detector is not None and yolo_detector is not None,
        "websocket": len(manager.active_connections) > 0,
        "recognition": recognition_service is not None,
        "tracking": tracking_service is not None,
    }

    # Overall health status
    all_services_healthy = all(services_status.values())
    overall_status = "healthy" if all_services_healthy else "degraded"

    return {
        "status": overall_status,
        "version": "0.1.0",
        "uptime": round(uptime_seconds, 2),
        "timestamp": time.time(),
        "services": services_status,
        "system": {
            "cpu_percent": round(cpu_percent, 1),
            "memory_percent": round(memory.percent, 1),
            "memory_available_mb": round(memory.available / 1024 / 1024, 1),
            "frame_count": frame_counter,
        },
    }


@app.get("/api/config")
async def get_config():
    """Get current detection configuration"""
    try:
        config = config_manager.get_config_dict()
        return {"success": True, "data": config, "timestamp": time.time()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get config: {str(e)}")


@app.patch("/api/config")
async def update_config(config_update: Dict[str, Any]):
    """Update detection configuration"""
    try:
        updated_config = config_manager.update_config(config_update)
        return {
            "success": True,
            "data": config_manager.get_config_dict(),
            "message": "Configuration updated successfully",
            "timestamp": time.time(),
        }
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Failed to update config: {str(e)}"
        )


@app.get("/api/stats")
async def get_stats():
    """Get detection and system statistics"""
    try:
        stats = stats_monitor.get_stats_dict()
        return {"success": True, "data": stats, "timestamp": time.time()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get stats: {str(e)}")


@app.get("/api/debug")
async def debug_status():
    """Debug endpoint to check detector status"""
    return {
        "camera_service": {
            "initialized": camera_service is not None,
            "running": camera_service.is_running if camera_service else False,
            "frame_count": frame_counter,
        },
        "detectors": {
            "face_detector": face_detector is not None,
            "yolo_detector": yolo_detector is not None,
            "recognition_service": recognition_service is not None,
            "tracking_service": tracking_service is not None,
        },
        "config": config_manager.get_config_dict(),
        "websocket_connections": len(manager.active_connections),
    }


@app.get("/api/cameras")
async def get_available_cameras():
    """Get list of available cameras"""
    import cv2

    cameras = []
    # Test up to 5 camera indices (reduced for speed)
    for i in range(5):
        try:
            cap = cv2.VideoCapture(i)
            # Set a timeout for opening camera
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Try to read a frame quickly
            ret, frame = cap.read()
            if ret and frame is not None:
                # Get camera properties
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)

                cameras.append(
                    {
                        "index": i,
                        "name": f"Câmera {i}",
                        "resolution": f"{width}x{height}",
                        "fps": fps,
                        "available": True,
                    }
                )
            cap.release()
        except Exception as e:
            print(f"Erro ao testar câmera {i}: {e}")
            continue

    return {"cameras": cameras, "count": len(cameras)}


# Video endpoints
@app.post("/video/start")
async def start_camera(camera_index: int = 0):
    """Start camera capture"""
    global camera_service, face_detector, yolo_detector, recognition_service, tracking_service

    try:
        # Initialize camera service
        camera_config = CameraConfig(
            camera_index=camera_index,
            width=current_config["camera_resolution"][0],
            height=current_config["camera_resolution"][1],
            fps=30,
            buffer_size=1,
        )

        camera_service = CameraService(camera_config)

        if not camera_service.start():
            raise HTTPException(status_code=500, detail="Failed to initialize camera")

        # Initialize detection services if not already done
        global face_detector, yolo_detector, recognition_service, tracking_service

        if face_detector is None:
            print("🔧 Initializing face detector...")
            try:
                face_detector = FaceDetector()
                print("✅ Face detector initialized")
            except Exception as e:
                print(f"❌ Failed to initialize face detector: {e}")
                face_detector = None

        if yolo_detector is None:
            print("🔧 Initializing YOLO detector...")
            try:
                yolo_detector = YOLODetector()
                print("✅ YOLO detector initialized")
            except Exception as e:
                print(f"❌ Failed to initialize YOLO detector: {e}")
                yolo_detector = None

        if recognition_service is None:
            print("🔧 Initializing recognition service...")
            try:
                recognition_service = FaceRecognitionService()
                print("✅ Recognition service initialized")
            except Exception as e:
                print(f"❌ Failed to initialize recognition service: {e}")
                recognition_service = None

        if tracking_service is None:
            print("🔧 Initializing tracking service...")
            try:
                tracking_service = ObjectTracker(TrackingConfig())
                print("✅ Tracking service initialized")
            except Exception as e:
                print(f"❌ Failed to initialize tracking service: {e}")
                tracking_service = None

        return {
            "message": f"Camera {camera_index} started successfully",
            "status": "success",
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start camera: {str(e)}")


@app.post("/video/stop")
async def stop_camera():
    """Stop camera capture"""
    global camera_service

    if camera_service:
        camera_service.stop()
        camera_service = None

    return {"message": "Camera stopped", "status": "success"}


@app.get("/video/status")
async def get_camera_status():
    """Get camera status"""
    if camera_service and camera_service.is_running:
        info = camera_service.get_frame_info()
        return {
            "is_running": True,
            "resolution": {
                "width": camera_service.config.width,
                "height": camera_service.config.height,
            },
            "fps": info.get("current_fps", 0),
            "frame_count": info.get("frame_count", 0),
            "uptime": info.get("uptime", 0),
        }
    return {
        "is_running": False,
        "resolution": {"width": 0, "height": 0},
        "fps": 0,
        "frame_count": 0,
        "uptime": 0,
    }


@app.get("/video/mjpeg")
async def mjpeg_stream():
    """MJPEG streaming endpoint"""
    if not camera_service or not camera_service.is_running:
        raise HTTPException(status_code=503, detail="Camera not available")

    def generate_mjpeg():
        while camera_service and camera_service.is_running:
            frame = camera_service.get_frame()
            if frame is not None:
                # Encode frame as JPEG
                _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_bytes = buffer.tobytes()

                # MJPEG format
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
                )

            time.sleep(1 / 30)  # 30 FPS

    return StreamingResponse(
        generate_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


# WebSocket endpoint
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time event streaming"""
    global frame_counter
    await manager.connect(websocket)
    try:
        while True:
            # Check for incoming messages
            try:
                data = await asyncio.wait_for(websocket.receive_text(), timeout=0.1)
                message = json.loads(data)
                print(f"📨 WebSocket message received: {message}")

                if message.get("type") == "start_detection":
                    print("🎬 Starting detection...")
                    camera_index = message.get("camera_index", 0)
                    # Start camera if not running
                    if not camera_service or not camera_service.is_running:
                        print(f"📹 Starting camera {camera_index}...")
                        await start_camera(camera_index)
                    await manager.send_personal_message(
                        json.dumps(
                            {
                                "type": "status",
                                "status": "running",
                                "timestamp": time.time(),
                            }
                        ),
                        websocket,
                    )
                    print("✅ Detection started successfully")

                elif message.get("type") == "stop_detection":
                    if camera_service:
                        camera_service.stop()
                    await manager.send_personal_message(
                        json.dumps(
                            {
                                "type": "status",
                                "status": "paused",
                                "timestamp": time.time(),
                            }
                        ),
                        websocket,
                    )

                elif message.get("type") == "get_config":
                    await manager.send_personal_message(
                        json.dumps(
                            {
                                "type": "config",
                                "config": config_manager.get_config_dict(),
                                "timestamp": time.time(),
                            }
                        ),
                        websocket,
                    )

                elif message.get("type") == "update_config":
                    new_config = message.get("config", {})
                    print(f"🔧 Updating config: {new_config}")

                    # Update current config with new values
                    try:
                        config_manager.update_config(new_config)
                        print(f"✅ Config updated successfully")
                    except Exception as e:
                        print(f"❌ Failed to update config: {e}")

                    await manager.send_personal_message(
                        json.dumps(
                            {
                                "type": "config",
                                "config": config_manager.get_config_dict(),
                                "timestamp": time.time(),
                            }
                        ),
                        websocket,
                    )

            except asyncio.TimeoutError:
                # No message received, continue with detection
                pass
            except json.JSONDecodeError:
                # Invalid JSON, ignore
                pass
            except RuntimeError as e:
                if "WebSocket is not connected" in str(e):
                    print("🔌 WebSocket disconnected, breaking loop")
                    break
                else:
                    raise

            # Send detection events
            if camera_service and camera_service.is_running:
                try:
                    frame = camera_service.get_frame()
                    if frame is not None:
                        # Skip frames for performance (process only every Nth frame)
                        frame_counter += 1
                        config = config_manager.get_current_config()

                        # Update stats
                        stats_monitor.update_frame_processed(frame_counter)

                        if frame_counter % (config.skip_frames + 1) != 0:
                            await asyncio.sleep(0.033)  # ~30 FPS
                            continue

                        if config.debug_mode:
                            print(f"🔍 Processing frame {frame_counter}")
                        # Run detection
                        detected_objects = []

                        # MODO SIMULADO PARA TESTE - detectar sempre uma face no centro
                        if config.debug_mode and frame_counter % 10 == 0:
                            # Simular detecção de face no centro da imagem
                            h, w = frame.shape[:2]
                            center_x, center_y = w // 2, h // 2
                            face_w, face_h = 100, 120

                            detected_objects.append(
                                DetectedObject(
                                    id="simulated_face",
                                    class_name="face",
                                    confidence=0.85,
                                    bounding_box=BoundingBox(
                                        x=center_x - face_w // 2,
                                        y=center_y - face_h // 2,
                                        width=face_w,
                                        height=face_h,
                                    ),
                                    name="Test Person",
                                )
                            )

                            if config.debug_mode:
                                print(f"🎭 Simulated detection: 1 face at center")

                        # Detecção real (quando os detectores estiverem funcionando)
                        if config.face_detection_enabled and face_detector:
                            faces = face_detector.detect_faces(frame)
                            if config.debug_mode:
                                print(f"👤 Detected {len(faces)} faces")

                            # Update detection stats
                            stats_monitor.update_detection_count(face_count=len(faces))

                            for face in faces:
                                x, y, w, h = face.bounding_box
                                # Skip invalid bounding boxes
                                if w <= 0 or h <= 0:
                                    continue
                                detected_objects.append(
                                    DetectedObject(
                                        id=f"face_{len(detected_objects)}",
                                        class_name="face",
                                        confidence=face.confidence,
                                        bounding_box=BoundingBox(
                                            x=x, y=y, width=w, height=h
                                        ),
                                        name=None,  # TODO: Add recognition
                                    )
                                )
                            if len(faces) > 0:
                                print(
                                    f"🔍 Face detection: {len(faces)} faces detected (enabled: {config.face_detection_enabled})"
                                )

                        if config.object_detection_enabled and yolo_detector:
                            objects = yolo_detector.detect_objects(frame)
                            if config.debug_mode:
                                print(f"🎯 Detected {len(objects)} objects")

                            # Update detection stats
                            stats_monitor.update_detection_count(
                                object_count=len(objects)
                            )

                            for obj in objects:
                                x, y, w, h = obj.bounding_box
                                # Skip invalid bounding boxes
                                if w <= 0 or h <= 0:
                                    continue
                                detected_objects.append(
                                    DetectedObject(
                                        id=f"obj_{len(detected_objects)}",
                                        class_name=obj.class_name,
                                        confidence=obj.confidence,
                                        bounding_box=BoundingBox(
                                            x=x, y=y, width=w, height=h
                                        ),
                                        track_id=(
                                            getattr(obj, "track_id", None)
                                            if config.tracking_enabled
                                            else None
                                        ),
                                    )
                                )
                            if len(objects) > 0:
                                print(
                                    f"🎯 Object detection: {len(objects)} objects detected (enabled: {config.object_detection_enabled})"
                                )

                        # Apply tracking if enabled
                        if (
                            config.tracking_enabled
                            and tracking_service
                            and detected_objects
                        ):
                            # Convert DetectedObject to format expected by tracking service
                            tracking_data = []
                            for obj in detected_objects:
                                bb = obj.bounding_box
                                tracking_data.append(
                                    (
                                        obj.class_name,
                                        (bb.x, bb.y, bb.width, bb.height),
                                        obj.confidence,
                                    )
                                )

                            tracked_objects = tracking_service.update_tracks(
                                tracking_data
                            )

                            # Update tracking stats
                            stats_monitor.update_tracking_count(len(tracked_objects))

                            # Update detected_objects with tracking IDs
                            for i, tracked_obj in enumerate(tracked_objects):
                                if i < len(detected_objects):
                                    detected_objects[i].track_id = tracked_obj.track_id
                            print(
                                f"🎯 Tracking: {len(tracked_objects)} objects tracked"
                            )

                        # Send detection event
                        event = WebSocketEvent(
                            type="objects",
                            frame_id=frame_counter,
                            timestamp=time.time(),
                            objects=detected_objects,
                        )

                        if config.debug_mode:
                            print(
                                f"📤 Sending {len(detected_objects)} detections to frontend"
                            )

                        await manager.send_personal_message(
                            event.model_dump_json(), websocket
                        )

                except Exception as e:
                    print(f"❌ Error in detection loop: {e}")
                    stats_monitor.record_error(str(e))
                    # Continue the loop even if there's an error
                    pass

            await asyncio.sleep(
                0.033
            )  # ~30 FPS - reduced sleep for better responsiveness

    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception as e:
        print(f"WebSocket error: {e}")
        manager.disconnect(websocket)
