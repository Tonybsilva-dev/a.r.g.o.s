"""
A.R.G.O.S YOLO Object Detection Module
Detecção de objetos usando YOLO via OpenCV DNN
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
class YOLOConfig:
    """Configuração para detecção YOLO"""

    # Arquivos do modelo
    model_path: str = "models/yolo/yolov8n.onnx"
    config_path: str = ""

    # Configurações de detecção
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.4
    input_size: Tuple[int, int] = (640, 640)

    # Configurações de classes
    classes_to_detect: Optional[List[int]] = None  # None = todas as classes
    enable_person_detection: bool = True
    enable_vehicle_detection: bool = True
    enable_object_detection: bool = True

    # Configurações de performance
    enable_gpu: bool = False
    enable_preprocessing: bool = True
    enable_postprocessing: bool = True


@dataclass
class DetectedObject:
    """Informações de um objeto detectado"""

    class_id: int
    class_name: str
    confidence: float
    bounding_box: Tuple[int, int, int, int]  # (x, y, width, height)
    center: Tuple[int, int]  # Centro do objeto
    area: int  # Área do bounding box


class YOLODetector:
    """
    Detector de objetos YOLO para A.R.G.O.S
    Suporta diferentes versões do YOLO via OpenCV DNN
    """

    def __init__(self, config: Optional[YOLOConfig] = None):
        """
        Inicializa o detector YOLO

        Args:
            config: Configuração do detector. Se None, usa configuração padrão
        """
        self.config = config or YOLOConfig()
        self.net = None
        self.output_layers = []
        self.class_names = []

        # Estatísticas
        self.detection_count = 0
        self.total_objects_detected = 0

        # Carregar nomes das classes COCO
        self._load_coco_classes()

        # Inicializar modelo
        self._load_model()

    def _load_coco_classes(self):
        """Carrega os nomes das classes COCO"""
        coco_classes = [
            "person",
            "bicycle",
            "car",
            "motorcycle",
            "airplane",
            "bus",
            "train",
            "truck",
            "boat",
            "traffic light",
            "fire hydrant",
            "stop sign",
            "parking meter",
            "bench",
            "bird",
            "cat",
            "dog",
            "horse",
            "sheep",
            "cow",
            "elephant",
            "bear",
            "zebra",
            "giraffe",
            "backpack",
            "umbrella",
            "handbag",
            "tie",
            "suitcase",
            "frisbee",
            "skis",
            "snowboard",
            "sports ball",
            "kite",
            "baseball bat",
            "baseball glove",
            "skateboard",
            "surfboard",
            "tennis racket",
            "bottle",
            "wine glass",
            "cup",
            "fork",
            "knife",
            "spoon",
            "bowl",
            "banana",
            "apple",
            "sandwich",
            "orange",
            "broccoli",
            "carrot",
            "hot dog",
            "pizza",
            "donut",
            "cake",
            "chair",
            "couch",
            "potted plant",
            "bed",
            "dining table",
            "toilet",
            "tv",
            "laptop",
            "mouse",
            "remote",
            "keyboard",
            "cell phone",
            "microwave",
            "oven",
            "toaster",
            "sink",
            "refrigerator",
            "book",
            "clock",
            "vase",
            "scissors",
            "teddy bear",
            "hair drier",
            "toothbrush",
        ]

        self.class_names = coco_classes
        logger.info(f"Carregadas {len(self.class_names)} classes COCO")

    def _load_model(self):
        """Carrega o modelo YOLO"""
        try:
            # Verificar se o arquivo do modelo existe
            if not os.path.exists(self.config.model_path):
                logger.warning(
                    f"Modelo YOLO não encontrado em: {self.config.model_path}"
                )
                logger.info("Usando modelo YOLO padrão do OpenCV")
                self._load_default_model()
                return

            # Carregar modelo YOLO
            if self.config.model_path.endswith(".onnx"):
                self.net = cv2.dnn.readNetFromONNX(self.config.model_path)
            elif self.config.model_path.endswith(".weights"):
                if not self.config.config_path or not os.path.exists(
                    self.config.config_path
                ):
                    logger.error("Arquivo de configuração necessário para .weights")
                    self._load_default_model()
                    return
                self.net = cv2.dnn.readNetFromDarknet(
                    self.config.config_path, self.config.model_path
                )
            else:
                logger.error(
                    f"Formato de modelo não suportado: {self.config.model_path}"
                )
                self._load_default_model()
                return

            # Configurar backend
            if self.config.enable_gpu and cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
                logger.info("YOLO configurado para usar GPU")
            else:
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                logger.info("YOLO configurado para usar CPU")

            # Obter camadas de saída
            self.output_layers = self.net.getUnconnectedOutLayersNames()

            logger.info(f"Modelo YOLO carregado: {self.config.model_path}")

        except Exception as e:
            logger.error(f"Erro ao carregar modelo YOLO: {e}")
            self._load_default_model()

    def _load_default_model(self):
        """Carrega modelo YOLO padrão"""
        try:
            # Tentar carregar modelo YOLOv4-tiny padrão
            config_path = "models/yolo/yolov4-tiny.cfg"
            weights_path = "models/yolo/yolov4-tiny.weights"

            if os.path.exists(config_path) and os.path.exists(weights_path):
                self.net = cv2.dnn.readNetFromDarknet(config_path, weights_path)
                self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
                self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
                self.output_layers = self.net.getUnconnectedOutLayersNames()
                logger.info("Modelo YOLOv4-tiny padrão carregado")
            else:
                logger.warning(
                    "Nenhum modelo YOLO disponível, usando detecção simulada"
                )
                self.net = None

        except Exception as e:
            logger.error(f"Erro ao carregar modelo padrão: {e}")
            self.net = None

    def _preprocess_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, float, float]:
        """
        Pré-processa o frame para YOLO

        Args:
            frame: Frame de entrada

        Returns:
            Tuple com (blob, scale_x, scale_y)
        """
        if not self.config.enable_preprocessing:
            return frame, 1.0, 1.0

        height, width = frame.shape[:2]

        # Criar blob
        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, self.config.input_size, swapRB=True, crop=False
        )

        # Calcular escalas para conversão de coordenadas
        scale_x = width / self.config.input_size[0]
        scale_y = height / self.config.input_size[1]

        return blob, scale_x, scale_y

    def _postprocess_detections(
        self, outputs: List[np.ndarray], scale_x: float, scale_y: float
    ) -> List[DetectedObject]:
        """
        Pós-processa as detecções YOLO

        Args:
            outputs: Saídas do modelo YOLO
            scale_x: Escala X para conversão de coordenadas
            scale_y: Escala Y para conversão de coordenadas

        Returns:
            Lista de objetos detectados
        """
        if not self.config.enable_postprocessing:
            return []

        boxes = []
        confidences = []
        class_ids = []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                # Verificar confiança mínima
                if confidence > self.config.confidence_threshold:
                    # Verificar se a classe deve ser detectada
                    if not self._should_detect_class(class_id):
                        continue

                    # Obter coordenadas do bounding box
                    center_x = int(detection[0] * scale_x)
                    center_y = int(detection[1] * scale_y)
                    width = int(detection[2] * scale_x)
                    height = int(detection[3] * scale_y)

                    # Calcular coordenadas do canto superior esquerdo
                    x = int(center_x - width / 2)
                    y = int(center_y - height / 2)

                    boxes.append([x, y, width, height])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        # Aplicar Non-Maximum Suppression
        if boxes:
            indices = cv2.dnn.NMSBoxes(
                boxes,
                confidences,
                self.config.confidence_threshold,
                self.config.nms_threshold,
            )

            if len(indices) > 0:
                indices = indices.flatten()
                detected_objects = []

                for i in indices:
                    x, y, w, h = boxes[i]
                    class_id = class_ids[i]
                    confidence = confidences[i]

                    # Obter nome da classe
                    class_name = (
                        self.class_names[class_id]
                        if class_id < len(self.class_names)
                        else f"class_{class_id}"
                    )

                    # Calcular centro e área
                    center = (x + w // 2, y + h // 2)
                    area = w * h

                    obj = DetectedObject(
                        class_id=class_id,
                        class_name=class_name,
                        confidence=confidence,
                        bounding_box=(x, y, w, h),
                        center=center,
                        area=area,
                    )
                    detected_objects.append(obj)

                return detected_objects

        return []

    def _should_detect_class(self, class_id: int) -> bool:
        """
        Verifica se uma classe deve ser detectada baseado na configuração

        Args:
            class_id: ID da classe

        Returns:
            True se a classe deve ser detectada
        """
        if self.config.classes_to_detect is not None:
            return class_id in self.config.classes_to_detect

        # Verificar categorias específicas
        if class_id == 0 and not self.config.enable_person_detection:  # person
            return False

        if (
            class_id in [1, 2, 3, 5, 7] and not self.config.enable_vehicle_detection
        ):  # vehicles
            return False

        if not self.config.enable_object_detection:
            return False

        return True

    def detect_objects(self, frame: np.ndarray) -> List[DetectedObject]:
        """
        Detecta objetos em um frame

        Args:
            frame: Frame de entrada (BGR)

        Returns:
            Lista de objetos detectados
        """
        try:
            if self.net is None:
                logger.warning("Modelo YOLO não carregado, retornando lista vazia")
                return []

            # Pré-processar frame
            blob, scale_x, scale_y = self._preprocess_frame(frame)

            # Executar detecção
            self.net.setInput(blob)
            outputs = self.net.forward(self.output_layers)

            # Pós-processar detecções
            detected_objects = self._postprocess_detections(outputs, scale_x, scale_y)

            # Atualizar estatísticas
            self.detection_count += 1
            self.total_objects_detected += len(detected_objects)

            return detected_objects

        except Exception as e:
            logger.error(f"Erro na detecção de objetos: {e}")
            return []

    def get_detection_stats(self) -> Dict[str, Any]:
        """
        Obtém estatísticas de detecção

        Returns:
            Dicionário com estatísticas
        """
        avg_objects_per_detection = (
            self.total_objects_detected / self.detection_count
            if self.detection_count > 0
            else 0
        )

        return {
            "detection_count": self.detection_count,
            "total_objects_detected": self.total_objects_detected,
            "avg_objects_per_detection": avg_objects_per_detection,
            "model_loaded": self.net is not None,
            "model_path": self.config.model_path,
            "input_size": self.config.input_size,
            "confidence_threshold": self.config.confidence_threshold,
            "nms_threshold": self.config.nms_threshold,
        }

    def update_config(self, new_config: YOLOConfig):
        """
        Atualiza configuração do detector

        Args:
            new_config: Nova configuração
        """
        self.config = new_config

        # Recarregar modelo se necessário
        if new_config.model_path != self.config.model_path:
            self._load_model()

    def get_class_names(self) -> List[str]:
        """Retorna lista de nomes das classes"""
        return self.class_names.copy()


# Instância global do detector YOLO
yolo_detector = YOLODetector()


def get_yolo_detector() -> YOLODetector:
    """Obtém a instância global do detector YOLO"""
    return yolo_detector
