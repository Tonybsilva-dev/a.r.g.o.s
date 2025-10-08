"""
A.R.G.O.S Video Streaming
MJPEG and WebRTC video streaming endpoints
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import cv2
import numpy as np
from typing import Generator
import asyncio
import time
from detector.camera_service import CameraService, CameraConfig

class VideoStreamer:
    """Handles video streaming functionality"""
    
    def __init__(self):
        self.camera_service: CameraService = None
        self.is_streaming = False
        self.frame_count = 0
        self.start_time = None
    
    def initialize_camera(self, camera_index: int = 0):
        """Initialize camera capture using CameraService"""
        try:
            config = CameraConfig(
                camera_index=camera_index,
                width=640,
                height=480,
                fps=30,
                buffer_size=1
            )
            
            self.camera_service = CameraService(config)
            
            if not self.camera_service.start():
                raise Exception(f"Could not start camera service for camera {camera_index}")
            
            print(f"Camera {camera_index} initialized successfully via CameraService")
            return True
            
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def release_camera(self):
        """Release camera resources"""
        if self.camera_service:
            self.camera_service.stop()
            self.camera_service = None
            print("Camera released")
    
    def get_frame(self) -> np.ndarray:
        """Get current frame from camera service"""
        if not self.camera_service:
            return None
        
        return self.camera_service.get_frame()
    
    def generate_mjpeg_stream(self) -> Generator[bytes, None, None]:
        """Generate MJPEG stream"""
        self.is_streaming = True
        self.start_time = time.time()
        
        while self.is_streaming:
            frame = self.get_frame()
            if frame is None:
                continue
            
            # Encode frame as JPEG
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_bytes = buffer.tobytes()
            
            # MJPEG format
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            
            self.frame_count += 1
            
            # Control frame rate
            time.sleep(1/30)  # 30 FPS
    
    def stop_streaming(self):
        """Stop video streaming"""
        self.is_streaming = False
        print("Video streaming stopped")
    
    def get_camera_info(self):
        """Get camera service information"""
        if self.camera_service:
            return self.camera_service.get_frame_info()
        return {"is_running": False, "error": "Camera not initialized"}

# Global video streamer instance
video_streamer = VideoStreamer()

async def mjpeg_stream():
    """MJPEG streaming endpoint"""
    if not video_streamer.camera_service or not video_streamer.camera_service.is_running:
        raise HTTPException(status_code=503, detail="Camera not available")
    
    return StreamingResponse(
        video_streamer.generate_mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

async def start_camera(camera_index: int = 0):
    """Start camera capture"""
    success = video_streamer.initialize_camera(camera_index)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to initialize camera")
    
    return {"message": f"Camera {camera_index} started", "status": "success"}

async def stop_camera():
    """Stop camera capture"""
    video_streamer.stop_streaming()
    video_streamer.release_camera()
    return {"message": "Camera stopped", "status": "success"}

async def get_camera_status():
    """Get camera status"""
    info = video_streamer.get_camera_info()
    return info
