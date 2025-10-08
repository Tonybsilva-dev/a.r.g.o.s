"""
A.R.G.O.S Configuration Manager
Gerencia configurações do sistema de detecção
"""

import json
import os
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class DetectionConfig:
    """Configuração principal do sistema de detecção"""

    # Configurações de detecção
    min_confidence: float = 0.3
    iou_threshold: float = 0.4

    # Configurações de algoritmos
    face_detection_enabled: bool = True
    object_detection_enabled: bool = True
    tracking_enabled: bool = True
    recognition_enabled: bool = False

    # Configurações de câmera
    camera_resolution: tuple = (640, 480)
    detection_mode: str = "fast"  # fast, balanced, accurate

    # Configurações de performance
    debug_mode: bool = False
    skip_frames: int = 2

    # Configurações específicas por detector
    face_detector_config: Dict[str, Any] = None
    yolo_detector_config: Dict[str, Any] = None
    tracking_config: Dict[str, Any] = None

    def __post_init__(self):
        if self.face_detector_config is None:
            self.face_detector_config = {
                "min_face_size": (30, 30),
                "scale_factor": 1.1,
                "min_neighbors": 5,
            }

        if self.yolo_detector_config is None:
            self.yolo_detector_config = {
                "model_path": "models/yolo/yolov4-tiny.weights",
                "config_path": "models/yolo/yolov4-tiny.cfg",
                "classes_path": "models/yolo/coco.names",
                "input_size": (416, 416),
            }

        if self.tracking_config is None:
            self.tracking_config = {
                "max_disappeared": 30,
                "max_distance": 50.0,
                "min_confidence": 0.3,
                "track_history_size": 10,
            }


class ConfigManager:
    """Gerenciador de configurações do sistema"""

    def __init__(self, config_file: str = "config.json"):
        self.config_file = config_file
        self._config: Optional[DetectionConfig] = None
        self._load_config()

    def _load_config(self) -> None:
        """Carrega configuração do arquivo ou cria padrão"""
        try:
            if os.path.exists(self.config_file):
                with open(self.config_file, "r") as f:
                    config_data = json.load(f)
                    self._config = DetectionConfig(**config_data)
                    logger.info(f"✅ Configuração carregada de {self.config_file}")
            else:
                self._config = DetectionConfig()
                self._save_config()
                logger.info("✅ Configuração padrão criada")
        except Exception as e:
            logger.error(f"❌ Erro ao carregar configuração: {e}")
            self._config = DetectionConfig()

    def _save_config(self) -> None:
        """Salva configuração atual no arquivo"""
        try:
            config_dict = asdict(self._config)
            with open(self.config_file, "w") as f:
                json.dump(config_dict, f, indent=2)
            logger.info(f"✅ Configuração salva em {self.config_file}")
        except Exception as e:
            logger.error(f"❌ Erro ao salvar configuração: {e}")

    def get_current_config(self) -> DetectionConfig:
        """Retorna a configuração atual"""
        return self._config

    def get_config_dict(self) -> Dict[str, Any]:
        """Retorna configuração como dicionário"""
        return asdict(self._config)

    def update_config(self, new_config: Dict[str, Any]) -> DetectionConfig:
        """Atualiza configuração com novos valores"""
        try:
            # Atualiza apenas os campos fornecidos
            current_dict = asdict(self._config)
            current_dict.update(new_config)

            # Valida e cria nova configuração
            self._config = DetectionConfig(**current_dict)
            self._save_config()

            logger.info(f"✅ Configuração atualizada: {list(new_config.keys())}")
            return self._config

        except Exception as e:
            logger.error(f"❌ Erro ao atualizar configuração: {e}")
            raise ValueError(f"Configuração inválida: {e}")

    def reset_to_default(self) -> DetectionConfig:
        """Reseta configuração para valores padrão"""
        self._config = DetectionConfig()
        self._save_config()
        logger.info("✅ Configuração resetada para padrão")
        return self._config

    def get_detector_config(self, detector_name: str) -> Dict[str, Any]:
        """Retorna configuração específica de um detector"""
        if detector_name == "face":
            return self._config.face_detector_config
        elif detector_name == "yolo":
            return self._config.yolo_detector_config
        elif detector_name == "tracking":
            return self._config.tracking_config
        else:
            raise ValueError(f"Detector desconhecido: {detector_name}")

    def update_detector_config(
        self, detector_name: str, config: Dict[str, Any]
    ) -> None:
        """Atualiza configuração específica de um detector"""
        if detector_name == "face":
            self._config.face_detector_config.update(config)
        elif detector_name == "yolo":
            self._config.yolo_detector_config.update(config)
        elif detector_name == "tracking":
            self._config.tracking_config.update(config)
        else:
            raise ValueError(f"Detector desconhecido: {detector_name}")

        self._save_config()
        logger.info(f"✅ Configuração do detector {detector_name} atualizada")


# Instância global do ConfigManager
config_manager = ConfigManager()


def get_config_manager() -> ConfigManager:
    """Retorna a instância global do ConfigManager"""
    return config_manager


def get_current_config() -> DetectionConfig:
    """Função de conveniência para obter configuração atual"""
    return config_manager.get_current_config()


def update_config(new_config: Dict[str, Any]) -> DetectionConfig:
    """Função de conveniência para atualizar configuração"""
    return config_manager.update_config(new_config)
