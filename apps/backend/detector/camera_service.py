"""
A.R.G.O.S Camera Service
Serviço de captura de câmera para detecção em tempo real
"""

import cv2
import numpy as np
import threading
import time
from typing import Optional, Tuple, Callable
from dataclasses import dataclass
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class CameraConfig:
    """Configuração da câmera"""
    camera_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    buffer_size: int = 1

class CameraService:
    """
    Serviço de captura de câmera para A.R.G.O.S
    Fornece acesso não-bloqueante aos frames da câmera
    """
    
    def __init__(self, config: Optional[CameraConfig] = None):
        """
        Inicializa o serviço de câmera
        
        Args:
            config: Configuração da câmera. Se None, usa configuração padrão
        """
        self.config = config or CameraConfig()
        self.camera: Optional[cv2.VideoCapture] = None
        self.is_running = False
        self.current_frame: Optional[np.ndarray] = None
        self.frame_lock = threading.Lock()
        self.capture_thread: Optional[threading.Thread] = None
        self.frame_count = 0
        self.start_time: Optional[float] = None
        self.last_fps_time = time.time()
        self.fps_counter = 0
        self.current_fps = 0.0
        
        # Callbacks para eventos
        self.on_frame_callback: Optional[Callable[[np.ndarray], None]] = None
        self.on_error_callback: Optional[Callable[[Exception], None]] = None
    
    def initialize_camera(self) -> bool:
        """
        Inicializa a câmera com as configurações especificadas
        
        Returns:
            bool: True se a câmera foi inicializada com sucesso
        """
        try:
            logger.info(f"Inicializando câmera {self.config.camera_index}")
            
            # Criar objeto VideoCapture
            self.camera = cv2.VideoCapture(self.config.camera_index)
            
            if not self.camera.isOpened():
                logger.error(f"Não foi possível abrir a câmera {self.config.camera_index}")
                return False
            
            # Configurar propriedades da câmera
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            self.camera.set(cv2.CAP_PROP_FPS, self.config.fps)
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, self.config.buffer_size)
            
            # Verificar se as configurações foram aplicadas
            actual_width = int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.camera.get(cv2.CAP_PROP_FPS)
            
            logger.info(f"Câmera inicializada: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")
            
            return True
            
        except Exception as e:
            logger.error(f"Erro ao inicializar câmera: {e}")
            if self.on_error_callback:
                self.on_error_callback(e)
            return False
    
    def start(self) -> bool:
        """
        Inicia a captura de frames em thread separada
        
        Returns:
            bool: True se a captura foi iniciada com sucesso
        """
        if self.is_running:
            logger.warning("Câmera já está rodando")
            return True
        
        if not self.initialize_camera():
            return False
        
        self.is_running = True
        self.start_time = time.time()
        self.frame_count = 0
        
        # Iniciar thread de captura
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        
        logger.info("Captura de câmera iniciada")
        return True
    
    def stop(self):
        """Para a captura de frames e libera recursos"""
        if not self.is_running:
            return
        
        logger.info("Parando captura de câmera")
        self.is_running = False
        
        # Aguardar thread de captura terminar
        if self.capture_thread and self.capture_thread.is_alive():
            self.capture_thread.join(timeout=2.0)
        
        # Liberar câmera
        if self.camera:
            self.camera.release()
            self.camera = None
        
        # Limpar frame atual
        with self.frame_lock:
            self.current_frame = None
        
        logger.info("Captura de câmera parada")
    
    def _capture_loop(self):
        """Loop principal de captura de frames"""
        frame_interval = 1.0 / self.config.fps
        
        while self.is_running:
            try:
                start_time = time.time()
                
                # Capturar frame
                ret, frame = self.camera.read()
                
                if not ret:
                    logger.warning("Falha ao capturar frame")
                    continue
                
                # Atualizar frame atual
                with self.frame_lock:
                    self.current_frame = frame.copy()
                
                self.frame_count += 1
                self.fps_counter += 1
                
                # Calcular FPS atual
                current_time = time.time()
                if current_time - self.last_fps_time >= 1.0:
                    self.current_fps = self.fps_counter / (current_time - self.last_fps_time)
                    self.fps_counter = 0
                    self.last_fps_time = current_time
                
                # Callback para frame
                if self.on_frame_callback:
                    try:
                        self.on_frame_callback(frame)
                    except Exception as e:
                        logger.error(f"Erro no callback de frame: {e}")
                
                # Controlar FPS
                elapsed = time.time() - start_time
                sleep_time = frame_interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                
            except Exception as e:
                logger.error(f"Erro no loop de captura: {e}")
                if self.on_error_callback:
                    self.on_error_callback(e)
                break
    
    def get_frame(self) -> Optional[np.ndarray]:
        """
        Obtém o frame mais recente
        
        Returns:
            np.ndarray: Frame atual ou None se não disponível
        """
        with self.frame_lock:
            return self.current_frame.copy() if self.current_frame is not None else None
    
    def get_frame_info(self) -> dict:
        """
        Obtém informações sobre o estado da câmera
        
        Returns:
            dict: Informações da câmera
        """
        uptime = time.time() - self.start_time if self.start_time else 0
        
        return {
            "is_running": self.is_running,
            "frame_count": self.frame_count,
            "current_fps": self.current_fps,
            "uptime": uptime,
            "config": {
                "width": self.config.width,
                "height": self.config.height,
                "fps": self.config.fps,
                "camera_index": self.config.camera_index
            }
        }
    
    def set_frame_callback(self, callback: Callable[[np.ndarray], None]):
        """
        Define callback para novos frames
        
        Args:
            callback: Função chamada para cada novo frame
        """
        self.on_frame_callback = callback
    
    def set_error_callback(self, callback: Callable[[Exception], None]):
        """
        Define callback para erros
        
        Args:
            callback: Função chamada quando ocorre erro
        """
        self.on_error_callback = callback
    
    def __enter__(self):
        """Context manager entry"""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.stop()

# Instância global do serviço de câmera
camera_service = CameraService()

def get_camera_service() -> CameraService:
    """Obtém a instância global do serviço de câmera"""
    return camera_service
