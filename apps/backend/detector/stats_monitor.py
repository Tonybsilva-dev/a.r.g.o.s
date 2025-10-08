"""
A.R.G.O.S Stats Monitor
Monitora métricas de performance do sistema
"""

import time
import psutil
import threading
from typing import Dict, Any, Optional
from dataclasses import dataclass, field
from collections import deque
import logging

logger = logging.getLogger(__name__)


@dataclass
class SystemStats:
    """Estatísticas do sistema"""

    # Performance metrics
    fps: float = 0.0
    frame_count: int = 0
    detection_count: int = 0

    # System metrics
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    memory_available_mb: float = 0.0

    # Detection metrics
    face_detections_per_second: float = 0.0
    object_detections_per_second: float = 0.0
    tracking_updates_per_second: float = 0.0

    # Timing metrics
    frame_processing_time_ms: float = 0.0
    detection_time_ms: float = 0.0
    websocket_send_time_ms: float = 0.0

    # Error metrics
    error_count: int = 0
    last_error: Optional[str] = None

    # Timestamps
    timestamp: float = field(default_factory=time.time)
    uptime_seconds: float = 0.0


class StatsMonitor:
    """Monitor de estatísticas do sistema"""

    def __init__(self, history_size: int = 100):
        self.history_size = history_size
        self._stats_history = deque(maxlen=history_size)
        self._current_stats = SystemStats()
        self._start_time = time.time()

        # Performance tracking
        self._frame_times = deque(maxlen=30)  # Last 30 frames
        self._detection_times = deque(maxlen=30)
        self._websocket_times = deque(maxlen=30)

        # Detection counters
        self._face_detection_count = 0
        self._object_detection_count = 0
        self._tracking_update_count = 0
        self._last_count_reset = time.time()

        # Error tracking
        self._error_count = 0
        self._last_error = None

        # Thread safety
        self._lock = threading.Lock()

    def update_frame_processed(self, frame_count: int) -> None:
        """Atualiza estatísticas quando um frame é processado"""
        with self._lock:
            self._current_stats.frame_count = frame_count
            self._current_stats.timestamp = time.time()
            self._current_stats.uptime_seconds = time.time() - self._start_time

    def update_detection_count(
        self, face_count: int = 0, object_count: int = 0
    ) -> None:
        """Atualiza contadores de detecção"""
        with self._lock:
            self._face_detection_count += face_count
            self._object_detection_count += object_count
            self._current_stats.detection_count = (
                self._face_detection_count + self._object_detection_count
            )

    def update_tracking_count(self, count: int = 1) -> None:
        """Atualiza contador de tracking"""
        with self._lock:
            self._tracking_update_count += count

    def record_frame_time(self, processing_time_ms: float) -> None:
        """Registra tempo de processamento de frame"""
        with self._lock:
            self._frame_times.append(processing_time_ms)
            self._current_stats.frame_processing_time_ms = processing_time_ms

    def record_detection_time(self, detection_time_ms: float) -> None:
        """Registra tempo de detecção"""
        with self._lock:
            self._detection_times.append(detection_time_ms)
            self._current_stats.detection_time_ms = detection_time_ms

    def record_websocket_time(self, send_time_ms: float) -> None:
        """Registra tempo de envio WebSocket"""
        with self._lock:
            self._websocket_times.append(send_time_ms)
            self._current_stats.websocket_send_time_ms = send_time_ms

    def record_error(self, error_message: str) -> None:
        """Registra um erro"""
        with self._lock:
            self._error_count += 1
            self._last_error = error_message
            self._current_stats.error_count = self._error_count
            self._current_stats.last_error = error_message

    def get_current_stats(self) -> SystemStats:
        """Retorna estatísticas atuais"""
        with self._lock:
            # Update system metrics
            self._current_stats.cpu_percent = psutil.cpu_percent(interval=0.1)
            memory = psutil.virtual_memory()
            self._current_stats.memory_percent = memory.percent
            self._current_stats.memory_available_mb = memory.available / 1024 / 1024

            # Calculate FPS
            if len(self._frame_times) > 1:
                avg_frame_time = sum(self._frame_times) / len(self._frame_times)
                self._current_stats.fps = (
                    1000.0 / avg_frame_time if avg_frame_time > 0 else 0.0
                )

            # Calculate detection rates
            time_since_reset = time.time() - self._last_count_reset
            if time_since_reset > 0:
                self._current_stats.face_detections_per_second = (
                    self._face_detection_count / time_since_reset
                )
                self._current_stats.object_detections_per_second = (
                    self._object_detection_count / time_since_reset
                )
                self._current_stats.tracking_updates_per_second = (
                    self._tracking_update_count / time_since_reset
                )

            # Reset counters every 10 seconds
            if time_since_reset > 10:
                self._face_detection_count = 0
                self._object_detection_count = 0
                self._tracking_update_count = 0
                self._last_count_reset = time.time()

            # Add to history
            self._stats_history.append(self._current_stats)

            return self._current_stats

    def get_stats_dict(self) -> Dict[str, Any]:
        """Retorna estatísticas como dicionário"""
        stats = self.get_current_stats()
        return {
            "performance": {
                "fps": round(stats.fps, 2),
                "frame_count": stats.frame_count,
                "detection_count": stats.detection_count,
                "uptime_seconds": round(stats.uptime_seconds, 2),
            },
            "system": {
                "cpu_percent": round(stats.cpu_percent, 1),
                "memory_percent": round(stats.memory_percent, 1),
                "memory_available_mb": round(stats.memory_available_mb, 1),
            },
            "detection": {
                "face_detections_per_second": round(
                    stats.face_detections_per_second, 2
                ),
                "object_detections_per_second": round(
                    stats.object_detections_per_second, 2
                ),
                "tracking_updates_per_second": round(
                    stats.tracking_updates_per_second, 2
                ),
            },
            "timing": {
                "frame_processing_time_ms": round(stats.frame_processing_time_ms, 2),
                "detection_time_ms": round(stats.detection_time_ms, 2),
                "websocket_send_time_ms": round(stats.websocket_send_time_ms, 2),
            },
            "errors": {
                "error_count": stats.error_count,
                "last_error": stats.last_error,
            },
            "timestamp": stats.timestamp,
        }

    def get_history(self) -> list:
        """Retorna histórico de estatísticas"""
        with self._lock:
            return [self.get_stats_dict() for _ in self._stats_history]

    def reset_stats(self) -> None:
        """Reseta todas as estatísticas"""
        with self._lock:
            self._current_stats = SystemStats()
            self._stats_history.clear()
            self._frame_times.clear()
            self._detection_times.clear()
            self._websocket_times.clear()
            self._face_detection_count = 0
            self._object_detection_count = 0
            self._tracking_update_count = 0
            self._error_count = 0
            self._last_error = None
            self._last_count_reset = time.time()
            self._start_time = time.time()
            logger.info("✅ Estatísticas resetadas")


# Instância global do StatsMonitor
stats_monitor = StatsMonitor()


def get_stats_monitor() -> StatsMonitor:
    """Retorna a instância global do StatsMonitor"""
    return stats_monitor


def get_current_stats() -> SystemStats:
    """Função de conveniência para obter estatísticas atuais"""
    return stats_monitor.get_current_stats()


def get_stats_dict() -> Dict[str, Any]:
    """Função de conveniência para obter estatísticas como dicionário"""
    return stats_monitor.get_stats_dict()
