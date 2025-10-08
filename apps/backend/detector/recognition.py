"""
A.R.G.O.S Recognition and Tracking Module
Reconhecimento facial LBPH e tracking de objetos SORT/DeepSORT
"""

import cv2
import numpy as np
import os
import pickle
import time
from typing import List, Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass
import logging
from pathlib import Path
import json

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RecognitionConfig:
    """Configuração para reconhecimento facial"""
    # Configurações LBPH
    lbph_radius: int = 1
    lbph_neighbors: int = 8
    lbph_grid_x: int = 8
    lbph_grid_y: int = 8
    
    # Configurações de reconhecimento
    confidence_threshold: float = 60.0  # LBPH usa distância, menor = melhor
    unknown_threshold: float = 80.0
    
    # Configurações de persistência
    model_path: str = "models/lbph_model.yml"
    faces_db_path: str = "models/faces_database.json"
    
    # Configurações de treinamento
    min_samples_per_person: int = 10
    max_samples_per_person: int = 100

@dataclass
class TrackingConfig:
    """Configuração para tracking de objetos"""
    # Configurações SORT
    max_disappeared: int = 30  # Frames antes de remover track
    max_distance: float = 50.0  # Distância máxima para associação
    
    # Configurações de confiança
    min_confidence: float = 0.3
    confidence_decay: float = 0.95
    
    # Configurações de persistência
    track_history_size: int = 10

@dataclass
class TrackedObject:
    """Objeto sendo rastreado"""
    track_id: int
    class_name: str
    bounding_box: Tuple[int, int, int, int]  # (x, y, width, height)
    confidence: float
    last_seen: float
    appearance_count: int
    history: List[Tuple[int, int, int, int]]  # Histórico de bounding boxes
    recognized_name: Optional[str] = None

@dataclass
class RecognizedFace:
    """Face reconhecida"""
    person_id: str
    person_name: str
    confidence: float
    bounding_box: Tuple[int, int, int, int]
    face_image: Optional[np.ndarray] = None

class FaceRecognitionService:
    """
    Serviço de reconhecimento facial usando LBPH
    """
    
    def __init__(self, config: Optional[RecognitionConfig] = None):
        """
        Inicializa o serviço de reconhecimento
        
        Args:
            config: Configuração do reconhecimento
        """
        self.config = config or RecognitionConfig()
        self.lbph_recognizer = None
        self.faces_database = {}  # {person_id: {"name": str, "samples": int}}
        self.next_person_id = 1
        
        # Estatísticas
        self.recognition_count = 0
        self.total_faces_recognized = 0
        
        # Inicializar
        self._load_database()
        self._initialize_recognizer()
    
    def _load_database(self):
        """Carrega o banco de dados de faces"""
        try:
            if os.path.exists(self.config.faces_db_path):
                with open(self.config.faces_db_path, 'r') as f:
                    self.faces_database = json.load(f)
                
                # Encontrar próximo ID disponível
                if self.faces_database:
                    max_id = max(int(k) for k in self.faces_database.keys())
                    self.next_person_id = max_id + 1
                
                logger.info(f"Banco de dados carregado: {len(self.faces_database)} pessoas")
            else:
                logger.info("Banco de dados não encontrado, criando novo")
                
        except Exception as e:
            logger.error(f"Erro ao carregar banco de dados: {e}")
            self.faces_database = {}
    
    def _save_database(self):
        """Salva o banco de dados de faces"""
        try:
            os.makedirs(os.path.dirname(self.config.faces_db_path), exist_ok=True)
            with open(self.config.faces_db_path, 'w') as f:
                json.dump(self.faces_database, f, indent=2)
            logger.info("Banco de dados salvo")
        except Exception as e:
            logger.error(f"Erro ao salvar banco de dados: {e}")
    
    def _initialize_recognizer(self):
        """Inicializa o reconhecedor LBPH"""
        try:
            # Verificar se cv2.face está disponível
            if hasattr(cv2, 'face'):
                self.lbph_recognizer = cv2.face.LBPHFaceRecognizer_create(
                    radius=self.config.lbph_radius,
                    neighbors=self.config.lbph_neighbors,
                    grid_x=self.config.lbph_grid_x,
                    grid_y=self.config.lbph_grid_y
                )
                
                # Tentar carregar modelo existente
                if os.path.exists(self.config.model_path):
                    self.lbph_recognizer.read(self.config.model_path)
                    logger.info("Modelo LBPH carregado")
                else:
                    logger.info("Modelo LBPH não encontrado, será criado no primeiro treinamento")
            else:
                logger.warning("cv2.face não disponível, usando reconhecimento simulado")
                self.lbph_recognizer = None
                
        except Exception as e:
            logger.error(f"Erro ao inicializar reconhecedor LBPH: {e}")
            self.lbph_recognizer = None
    
    def _preprocess_face(self, face_image: np.ndarray) -> np.ndarray:
        """
        Pré-processa uma imagem de face
        
        Args:
            face_image: Imagem da face
            
        Returns:
            Face pré-processada
        """
        # Converter para escala de cinza se necessário
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image
        
        # Redimensionar para tamanho padrão
        resized = cv2.resize(gray, (100, 100))
        
        # Aplicar equalização de histograma
        equalized = cv2.equalizeHist(resized)
        
        return equalized
    
    def add_person(self, person_name: str, face_images: List[np.ndarray]) -> str:
        """
        Adiciona uma nova pessoa ao sistema
        
        Args:
            person_name: Nome da pessoa
            face_images: Lista de imagens da face
            
        Returns:
            ID da pessoa
        """
        try:
            if len(face_images) < self.config.min_samples_per_person:
                raise ValueError(f"Mínimo de {self.config.min_samples_per_person} amostras necessárias")
            
            # Limitar número de amostras
            if len(face_images) > self.config.max_samples_per_person:
                face_images = face_images[:self.config.max_samples_per_person]
            
            # Gerar ID único
            person_id = str(self.next_person_id)
            self.next_person_id += 1
            
            # Pré-processar faces
            processed_faces = []
            labels = []
            
            for face_img in face_images:
                processed_face = self._preprocess_face(face_img)
                processed_faces.append(processed_face)
                labels.append(int(person_id))
            
            # Adicionar ao banco de dados
            self.faces_database[person_id] = {
                "name": person_name,
                "samples": len(processed_faces)
            }
            
            # Treinar modelo
            if self.lbph_recognizer is None:
                self._initialize_recognizer()
            
            if self.lbph_recognizer is not None:
                # Se já existem dados, retreinar com todos
                if os.path.exists(self.config.model_path):
                    # Carregar dados existentes
                    existing_faces, existing_labels = self._load_training_data()
                    existing_faces.extend(processed_faces)
                    existing_labels.extend(labels)
                    
                    self.lbph_recognizer.train(existing_faces, np.array(existing_labels))
                else:
                    # Primeiro treinamento
                    self.lbph_recognizer.train(processed_faces, np.array(labels))
                
                # Salvar modelo
                os.makedirs(os.path.dirname(self.config.model_path), exist_ok=True)
                self.lbph_recognizer.write(self.config.model_path)
                
                # Salvar banco de dados
                self._save_database()
                
                logger.info(f"Pessoa '{person_name}' adicionada com {len(processed_faces)} amostras")
                return person_id
            else:
                # Modo simulado quando cv2.face não está disponível
                logger.info(f"Pessoa '{person_name}' adicionada em modo simulado com {len(processed_faces)} amostras")
                
                # Salvar banco de dados
                self._save_database()
                
                return person_id
                
        except Exception as e:
            logger.error(f"Erro ao adicionar pessoa: {e}")
            raise
    
    def _load_training_data(self) -> Tuple[List[np.ndarray], List[int]]:
        """Carrega dados de treinamento existentes"""
        # Esta é uma implementação simplificada
        # Em produção, seria necessário salvar/carregar os dados de treinamento
        return [], []
    
    def recognize_face(self, face_image: np.ndarray) -> Optional[RecognizedFace]:
        """
        Reconhece uma face
        
        Args:
            face_image: Imagem da face
            
        Returns:
            Informações da face reconhecida ou None
        """
        try:
            if self.lbph_recognizer is None:
                # Implementação simulada quando cv2.face não está disponível
                return self._simulate_recognition(face_image)
            
            # Pré-processar face
            processed_face = self._preprocess_face(face_image)
            
            # Reconhecer
            label, confidence = self.lbph_recognizer.predict(processed_face)
            
            # Verificar confiança
            if confidence < self.config.confidence_threshold:
                person_id = str(label)
                if person_id in self.faces_database:
                    person_name = self.faces_database[person_id]["name"]
                    
                    # Atualizar estatísticas
                    self.recognition_count += 1
                    self.total_faces_recognized += 1
                    
                    return RecognizedFace(
                        person_id=person_id,
                        person_name=person_name,
                        confidence=confidence,
                        bounding_box=(0, 0, 0, 0),  # Será preenchido pelo chamador
                        face_image=processed_face
                    )
            
            return None
            
        except Exception as e:
            logger.error(f"Erro no reconhecimento: {e}")
            return None
    
    def _simulate_recognition(self, face_image: np.ndarray) -> Optional[RecognizedFace]:
        """
        Simula reconhecimento quando cv2.face não está disponível
        
        Args:
            face_image: Imagem da face
            
        Returns:
            Face reconhecida simulada ou None
        """
        # Simulação simples baseada no tamanho da imagem
        if len(self.faces_database) == 0:
            return None
        
        # Usar primeira pessoa do banco para simulação
        person_id = list(self.faces_database.keys())[0]
        person_name = self.faces_database[person_id]["name"]
        
        # Simular confiança baseada no tamanho da face
        face_area = face_image.shape[0] * face_image.shape[1]
        simulated_confidence = max(30.0, 100.0 - (face_area / 1000.0))
        
        if simulated_confidence < self.config.confidence_threshold:
            self.recognition_count += 1
            self.total_faces_recognized += 1
            
            return RecognizedFace(
                person_id=person_id,
                person_name=person_name,
                confidence=simulated_confidence,
                bounding_box=(0, 0, 0, 0),
                face_image=face_image
            )
        
        return None
    
    def get_database_info(self) -> Dict[str, Any]:
        """Retorna informações do banco de dados"""
        return {
            "total_people": len(self.faces_database),
            "people": self.faces_database,
            "next_id": self.next_person_id,
            "model_loaded": self.lbph_recognizer is not None
        }

class ObjectTracker:
    """
    Rastreador de objetos usando algoritmo SORT simplificado
    """
    
    def __init__(self, config: Optional[TrackingConfig] = None):
        """
        Inicializa o rastreador
        
        Args:
            config: Configuração do tracking
        """
        self.config = config or TrackingConfig()
        self.tracks = {}  # {track_id: TrackedObject}
        self.next_track_id = 1
        self.frame_count = 0
        
        # Estatísticas
        self.total_tracks_created = 0
        self.total_tracks_lost = 0
    
    def _calculate_iou(self, box1: Tuple[int, int, int, int], 
                      box2: Tuple[int, int, int, int]) -> float:
        """
        Calcula Intersection over Union (IoU) entre duas bounding boxes
        
        Args:
            box1: Primeira bounding box (x, y, w, h)
            box2: Segunda bounding box (x, y, w, h)
            
        Returns:
            IoU entre 0 e 1
        """
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Calcular interseção
        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)
        
        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0
        
        intersection = (xi2 - xi1) * (yi2 - yi1)
        
        # Calcular união
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_distance(self, box1: Tuple[int, int, int, int], 
                           box2: Tuple[int, int, int, int]) -> float:
        """
        Calcula distância entre centros de duas bounding boxes
        
        Args:
            box1: Primeira bounding box (x, y, w, h)
            box2: Segunda bounding box (x, y, w, h)
            
        Returns:
            Distância euclidiana
        """
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        center1_x = x1 + w1 // 2
        center1_y = y1 + h1 // 2
        center2_x = x2 + w2 // 2
        center2_y = y2 + h2 // 2
        
        return np.sqrt((center1_x - center2_x)**2 + (center1_y - center2_y)**2)
    
    def update_tracks(self, detections: List[Tuple[str, Tuple[int, int, int, int], float]]) -> List[TrackedObject]:
        """
        Atualiza tracks com novas detecções
        
        Args:
            detections: Lista de (class_name, bounding_box, confidence)
            
        Returns:
            Lista de objetos rastreados
        """
        self.frame_count += 1
        current_time = time.time()
        
        # Remover tracks antigos
        tracks_to_remove = []
        for track_id, track in self.tracks.items():
            if current_time - track.last_seen > self.config.max_disappeared / 30.0:  # Assumindo 30 FPS
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
            self.total_tracks_lost += 1
        
        # Associar detecções com tracks existentes
        used_detections = set()
        
        for track_id, track in self.tracks.items():
            best_detection = None
            best_distance = float('inf')
            best_detection_idx = -1
            
            for i, (class_name, bbox, confidence) in enumerate(detections):
                if i in used_detections:
                    continue
                
                if class_name != track.class_name:
                    continue
                
                distance = self._calculate_distance(track.bounding_box, bbox)
                
                if distance < self.config.max_distance and distance < best_distance:
                    best_distance = distance
                    best_detection = (class_name, bbox, confidence)
                    best_detection_idx = i
            
            if best_detection is not None:
                # Atualizar track
                class_name, bbox, confidence = best_detection
                track.bounding_box = bbox
                track.confidence = confidence
                track.last_seen = current_time
                track.appearance_count += 1
                
                # Adicionar ao histórico
                track.history.append(bbox)
                if len(track.history) > self.config.track_history_size:
                    track.history.pop(0)
                
                used_detections.add(best_detection_idx)
        
        # Criar novos tracks para detecções não associadas
        for i, (class_name, bbox, confidence) in enumerate(detections):
            if i not in used_detections and confidence >= self.config.min_confidence:
                track = TrackedObject(
                    track_id=self.next_track_id,
                    class_name=class_name,
                    bounding_box=bbox,
                    confidence=confidence,
                    last_seen=current_time,
                    appearance_count=1,
                    history=[bbox]
                )
                
                self.tracks[self.next_track_id] = track
                self.next_track_id += 1
                self.total_tracks_created += 1
        
        return list(self.tracks.values())
    
    def get_tracking_stats(self) -> Dict[str, Any]:
        """Retorna estatísticas de tracking"""
        return {
            "active_tracks": len(self.tracks),
            "total_tracks_created": self.total_tracks_created,
            "total_tracks_lost": self.total_tracks_lost,
            "frame_count": self.frame_count
        }

# Instâncias globais
face_recognition_service = FaceRecognitionService()
object_tracker = ObjectTracker()

def get_face_recognition_service() -> FaceRecognitionService:
    """Obtém a instância global do serviço de reconhecimento facial"""
    return face_recognition_service

def get_object_tracker() -> ObjectTracker:
    """Obtém a instância global do rastreador de objetos"""
    return object_tracker
