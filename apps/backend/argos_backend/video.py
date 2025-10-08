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

class VideoStreamer:
    """Handles video streaming functionality"""
    
    def __init__(self):
        self.camera = None
        self.is_streaming = False
        self.frame_count = 0
        self.start_time = None
    
    def initialize_camera(self, camera_index: int = 0):
        """Initialize camera capture"""
        try:
            self.camera = cv2.VideoCapture(camera_index)
            if not self.camera.isOpened():
                raise Exception(f"Could not open camera {camera_index}")
            
            # Set camera properties
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.camera.set(cv2.CAP_PROP_FPS, 30)
            
            print(f"Camera {camera_index} initialized successfully")
            return True
            
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def release_camera(self):
        """Release camera resources"""
        if self.camera:
            self.camera.release()
            self.camera = None
            print("Camera released")
    
    def get_frame(self) -> np.ndarray:
        """Get current frame from camera"""
        if not self.camera or not self.camera.isOpened():
            return None
        
        ret, frame = self.camera.read()
        if not ret:
            return None
        
        return frame
    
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
            await asyncio.sleep(1/30)  # 30 FPS
    
    def stop_streaming(self):
        """Stop video streaming"""
        self.is_streaming = False
        print("Video streaming stopped")

# Global video streamer instance
video_streamer = VideoStreamer()

async def mjpeg_stream():
    """MJPEG streaming endpoint"""
    if not video_streamer.camera or not video_streamer.camera.isOpened():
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
    return {
        "is_initialized": video_streamer.camera is not None and video_streamer.camera.isOpened(),
        "is_streaming": video_streamer.is_streaming,
        "frame_count": video_streamer.frame_count,
        "uptime": time.time() - video_streamer.start_time if video_streamer.start_time else 0
    }
