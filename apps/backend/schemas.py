"""
A.R.G.O.S Pydantic Schemas
Data validation and serialization for API endpoints
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Tuple
from enum import Enum
import time


class DetectionType(str, Enum):
    """Types of detection"""

    FACE = "face"
    PERSON = "person"
    OBJECT = "object"


class DetectionStatus(str, Enum):
    """Detection service status"""

    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"


class BoundingBox(BaseModel):
    """Bounding box coordinates"""

    x: int = Field(..., ge=0, description="X coordinate")
    y: int = Field(..., ge=0, description="Y coordinate")
    width: int = Field(..., ge=0, description="Width")
    height: int = Field(..., ge=0, description="Height")


class DetectedObject(BaseModel):
    """Detected object information"""

    id: str = Field(..., description="Unique identifier")
    class_name: str = Field(..., description="Object class name")
    confidence: float = Field(..., ge=0, le=1, description="Detection confidence")
    bounding_box: BoundingBox = Field(..., description="Object bounding box")
    name: Optional[str] = Field(None, description="Recognized name (for faces)")
    track_id: Optional[int] = Field(None, description="Tracking ID")


class WebSocketEvent(BaseModel):
    """WebSocket event structure"""

    type: str = Field(..., description="Event type")
    frame_id: Optional[int] = Field(None, description="Frame sequence number")
    timestamp: float = Field(default_factory=time.time, description="Event timestamp")
    objects: Optional[List[DetectedObject]] = Field(
        None, description="Detected objects"
    )
    status: Optional[DetectionStatus] = Field(None, description="Detection status")


class DetectionConfig(BaseModel):
    """Detection configuration"""

    enable_faces: bool = Field(True, description="Enable face detection")
    enable_people: bool = Field(True, description="Enable people detection")
    enable_objects: bool = Field(True, description="Enable object detection")
    confidence_threshold: float = Field(
        0.5, ge=0, le=1, description="Confidence threshold"
    )
    tracking_enabled: bool = Field(True, description="Enable object tracking")


class CameraStatus(BaseModel):
    """Camera service status"""

    is_running: bool = Field(..., description="Camera is running")
    fps: float = Field(..., ge=0, description="Current FPS")
    resolution: Dict[str, int] = Field(..., description="Camera resolution")
    detection_mode: str = Field(..., description="Detection mode")


class ApiResponse(BaseModel):
    """Standard API response"""

    success: bool = Field(..., description="Request success status")
    data: Optional[Any] = Field(None, description="Response data")
    error: Optional[str] = Field(None, description="Error message")
    timestamp: float = Field(
        default_factory=time.time, description="Response timestamp"
    )


class HealthResponse(BaseModel):
    """Health check response"""

    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    uptime: float = Field(..., ge=0, description="Service uptime in seconds")
    services: Dict[str, bool] = Field(..., description="Service status")


class DetectionStats(BaseModel):
    """Detection statistics"""

    fps: float = Field(..., ge=0, description="Frames per second")
    detections_per_second: float = Field(..., ge=0, description="Detections per second")
    active_detections: int = Field(..., ge=0, description="Active detections count")
    uptime: float = Field(..., ge=0, description="Service uptime")


class CameraConfig(BaseModel):
    """Camera configuration"""

    camera_index: int = Field(0, ge=0, description="Camera device index")
    width: int = Field(640, gt=0, description="Frame width")
    height: int = Field(480, gt=0, description="Frame height")
    fps: int = Field(30, gt=0, description="Target FPS")


class WebSocketMessage(BaseModel):
    """WebSocket message structure"""

    type: str = Field(..., description="Message type")
    data: Optional[Dict[str, Any]] = Field(None, description="Message data")
    timestamp: float = Field(default_factory=time.time, description="Message timestamp")
