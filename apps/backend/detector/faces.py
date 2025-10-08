"""
A.R.G.O.S Face Detection Module
Detecção facial usando Haar Cascade e DNN para máxima precisão
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import logging
import os
from pathlib import Path

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class FaceDetectionConfig:
    """Configuração para detecção facial"""
    # Método de detecção
    method: str = "haar"  # "haar" ou "dnn"
    
    # Configurações Haar Cascade
    haar_scale_factor: float = 1.1
    haar_min_neighbors: int = 5
    haar_min_size: Tuple[int, int] = (30, 30)
    haar_max_size: Tuple[int, int] = (300, 300)
    
    # Configurações DNN
    dnn_confidence_threshold: float = 0.5
    dnn_nms_threshold: float = 0.4
    
    # Configurações gerais
    enable_preprocessing: bool = True
    enable_postprocessing: bool = True

@dataclass
class DetectedFace:
    """Informações de uma face detectada"""
    bounding_box: Tuple[int, int, int, int]  # (x, y, width, height)
    confidence: float
    landmarks: Optional[List[Tuple[int, int]]] = None
    face_id: Optional[str] = None

class FaceDetector:
    """
    Detector de faces para A.R.G.O.S
    Suporta múltiplos métodos de detecção (Haar Cascade e DNN)
    """
    
    def __init__(self, config: Optional[FaceDetectionConfig] = None):
        """
        Inicializa o detector de faces
        
        Args:
            config: Configuração do detector. Se None, usa configuração padrão
        """
        self.config = config or FaceDetectionConfig()
        self.haar_cascade = None
        self.dnn_net = None
        self.dnn_input_size = (300, 300)
        self.dnn_mean_values = (104, 117, 123)
        
        # Estatísticas
        self.detection_count = 0
        self.total_faces_detected = 0
        
        # Inicializar modelos
        self._load_models()
    
    def _load_models(self):
        """Carrega os modelos de detecção"""
        try:
            # Carregar Haar Cascade
            self._load_haar_cascade()
            
            # Carregar DNN (opcional)
            if self.config.method == "dnn":
                self._load_dnn_model()
            
            logger.info(f"Modelos de detecção facial carregados: {self.config.method}")
            
        except Exception as e:
            logger.error(f"Erro ao carregar modelos de detecção: {e}")
            raise
    
    def _load_haar_cascade(self):
        """Carrega o classificador Haar Cascade"""
        try:
            # Tentar diferentes caminhos para o arquivo Haar
            haar_paths = [
                "models/haar_cascades/haarcascade_frontalface_default.xml",
                "apps/backend/models/haar_cascades/haarcascade_frontalface_default.xml",
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            ]
            
            for path in haar_paths:
                if os.path.exists(path):
                    self.haar_cascade = cv2.CascadeClassifier(path)
                    if not self.haar_cascade.empty():
                        logger.info(f"Haar Cascade carregado de: {path}")
                        return
            
            # Se não encontrou arquivo local, usar o padrão do OpenCV
            self.haar_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            logger.info("Haar Cascade carregado (padrão OpenCV)")
            
        except Exception as e:
            logger.error(f"Erro ao carregar Haar Cascade: {e}")
            raise
    
    def _load_dnn_model(self):
        """Carrega o modelo DNN para detecção facial"""
        try:
            # Caminhos para os arquivos DNN
            prototxt_path = "models/dnn/opencv_face_detector.pbtxt"
            model_path = "models/dnn/opencv_face_detector_uint8.pb"
            
            # Verificar se os arquivos existem
            if not os.path.exists(prototxt_path) or not os.path.exists(model_path):
                logger.warning("Arquivos DNN não encontrados, usando apenas Haar Cascade")
                self.config.method = "haar"
                return
            
            # Carregar modelo DNN
            self.dnn_net = cv2.dnn.readNetFromTensorflow(model_path, prototxt_path)
            logger.info("Modelo DNN carregado com sucesso")
            
        except Exception as e:
            logger.warning(f"Erro ao carregar modelo DNN: {e}, usando apenas Haar Cascade")
            self.config.method = "haar"
    
    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Pré-processa o frame para melhorar a detecção
        
        Args:
            frame: Frame de entrada
            
        Returns:
            Frame pré-processado
        """
        if not self.config.enable_preprocessing:
            return frame
        
        # Converter para escala de cinza se necessário
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        # Aplicar equalização de histograma para melhorar contraste
        equalized = cv2.equalizeHist(gray)
        
        return equalized
    
    def _detect_faces_haar(self, frame: np.ndarray) -> List[DetectedFace]:
        """
        Detecta faces usando Haar Cascade
        
        Args:
            frame: Frame de entrada
            
        Returns:
            Lista de faces detectadas
        """
        if self.haar_cascade is None:
            return []
        
        # Detectar faces
        faces = self.haar_cascade.detectMultiScale(
            frame,
            scaleFactor=self.config.haar_scale_factor,
            minNeighbors=self.config.haar_min_neighbors,
            minSize=self.config.haar_min_size,
            maxSize=self.config.haar_max_size,
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        detected_faces = []
        for (x, y, w, h) in faces:
            # Calcular confiança baseada no tamanho da face
            confidence = min(1.0, (w * h) / (self.config.haar_min_size[0] * self.config.haar_min_size[1]))
            
            face = DetectedFace(
                bounding_box=(x, y, w, h),
                confidence=confidence
            )
            detected_faces.append(face)
        
        return detected_faces
    
    def _detect_faces_dnn(self, frame: np.ndarray) -> List[DetectedFace]:
        """
        Detecta faces usando DNN
        
        Args:
            frame: Frame de entrada
            
        Returns:
            Lista de faces detectadas
        """
        if self.dnn_net is None:
            return []
        
        # Preparar blob para DNN
        blob = cv2.dnn.blobFromImage(
            frame, 1.0, self.dnn_input_size, self.dnn_mean_values, swapRB=True, crop=False
        )
        
        # Executar detecção
        self.dnn_net.setInput(blob)
        detections = self.dnn_net.forward()
        
        detected_faces = []
        h, w = frame.shape[:2]
        
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.config.dnn_confidence_threshold:
                # Calcular coordenadas da bounding box
                x1 = int(detections[0, 0, i, 3] * w)
                y1 = int(detections[0, 0, i, 4] * h)
                x2 = int(detections[0, 0, i, 5] * w)
                y2 = int(detections[0, 0, i, 6] * h)
                
                # Converter para formato (x, y, width, height)
                x, y, width, height = x1, y1, x2 - x1, y2 - y1
                
                face = DetectedFace(
                    bounding_box=(x, y, width, height),
                    confidence=confidence
                )
                detected_faces.append(face)
        
        return detected_faces
    
    def _postprocess_detections(self, faces: List[DetectedFace]) -> List[DetectedFace]:
        """
        Pós-processa as detecções (NMS, filtros, etc.)
        
        Args:
            faces: Lista de faces detectadas
            
        Returns:
            Lista de faces pós-processadas
        """
        if not self.config.enable_postprocessing or not faces:
            return faces
        
        # Aplicar Non-Maximum Suppression se necessário
        if len(faces) > 1 and self.config.method == "dnn":
            faces = self._apply_nms(faces)
        
        # Filtrar faces muito pequenas ou muito grandes
        faces = self._filter_by_size(faces)
        
        return faces
    
    def _apply_nms(self, faces: List[DetectedFace]) -> List[DetectedFace]:
        """Aplica Non-Maximum Suppression"""
        if len(faces) <= 1:
            return faces
        
        # Converter para formato OpenCV NMS
        boxes = []
        scores = []
        
        for face in faces:
            x, y, w, h = face.bounding_box
            boxes.append([x, y, x + w, y + h])
            scores.append(face.confidence)
        
        boxes = np.array(boxes, dtype=np.float32)
        scores = np.array(scores, dtype=np.float32)
        
        # Aplicar NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(), scores.tolist(), 
            self.config.dnn_confidence_threshold, 
            self.config.dnn_nms_threshold
        )
        
        if len(indices) > 0:
            indices = indices.flatten()
            return [faces[i] for i in indices]
        
        return faces
    
    def _filter_by_size(self, faces: List[DetectedFace]) -> List[DetectedFace]:
        """Filtra faces por tamanho"""
        filtered_faces = []
        
        for face in faces:
            x, y, w, h = face.bounding_box
            
            # Verificar tamanho mínimo e máximo
            if (w >= self.config.haar_min_size[0] and h >= self.config.haar_min_size[1] and
                w <= self.config.haar_max_size[0] and h <= self.config.haar_max_size[1]):
                filtered_faces.append(face)
        
        return filtered_faces
    
    def detect_faces(self, frame: np.ndarray) -> List[DetectedFace]:
        """
        Detecta faces em um frame
        
        Args:
            frame: Frame de entrada (BGR ou grayscale)
            
        Returns:
            Lista de faces detectadas
        """
        try:
            # Pré-processar frame
            processed_frame = self._preprocess_frame(frame)
            
            # Detectar faces baseado no método configurado
            if self.config.method == "haar":
                faces = self._detect_faces_haar(processed_frame)
            elif self.config.method == "dnn":
                faces = self._detect_faces_dnn(frame)  # DNN usa frame original
            else:
                logger.error(f"Método de detecção inválido: {self.config.method}")
                return []
            
            # Pós-processar detecções
            faces = self._postprocess_detections(faces)
            
            # Atualizar estatísticas
            self.detection_count += 1
            self.total_faces_detected += len(faces)
            
            return faces
            
        except Exception as e:
            logger.error(f"Erro na detecção de faces: {e}")
            return []
    
    def get_detection_stats(self) -> Dict[str, Any]:
        """
        Obtém estatísticas de detecção
        
        Returns:
            Dicionário com estatísticas
        """
        avg_faces_per_detection = (
            self.total_faces_detected / self.detection_count 
            if self.detection_count > 0 else 0
        )
        
        return {
            "detection_count": self.detection_count,
            "total_faces_detected": self.total_faces_detected,
            "avg_faces_per_detection": avg_faces_per_detection,
            "method": self.config.method,
            "models_loaded": {
                "haar_cascade": self.haar_cascade is not None,
                "dnn_net": self.dnn_net is not None
            }
        }
    
    def update_config(self, new_config: FaceDetectionConfig):
        """
        Atualiza configuração do detector
        
        Args:
            new_config: Nova configuração
        """
        self.config = new_config
        
        # Recarregar modelos se necessário
        if new_config.method != self.config.method:
            self._load_models()

# Instância global do detector de faces
face_detector = FaceDetector()

def get_face_detector() -> FaceDetector:
    """Obtém a instância global do detector de faces"""
    return face_detector
