"""
Exemplo de integração FaceDetector + CameraService
Demonstra detecção facial em tempo real
"""

import sys
import os
import time
import cv2
import numpy as np

# Adicionar o diretório pai ao path para importar módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector.camera_service import CameraService, CameraConfig
from detector.faces import FaceDetector, FaceDetectionConfig

def draw_face_detections(frame, faces):
    """Desenha bounding boxes das faces detectadas"""
    for i, face in enumerate(faces):
        x, y, w, h = face.bounding_box
        
        # Desenhar retângulo
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Desenhar label com confiança
        label = f"Face {i+1}: {face.confidence:.2f}"
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    return frame

def real_time_face_detection():
    """Detecção facial em tempo real"""
    print("🚀 Iniciando detecção facial em tempo real")
    print("Pressione 'q' para sair")
    
    # Configurar câmera
    camera_config = CameraConfig(
        camera_index=0,
        width=640,
        height=480,
        fps=30
    )
    
    # Configurar detector
    face_config = FaceDetectionConfig(
        method="haar",
        haar_scale_factor=1.1,
        haar_min_neighbors=5,
        haar_min_size=(30, 30)
    )
    
    # Inicializar serviços
    camera = CameraService(camera_config)
    detector = FaceDetector(face_config)
    
    try:
        # Iniciar câmera
        if not camera.start():
            print("❌ Erro ao iniciar câmera")
            return
        
        print("✅ Câmera iniciada")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            # Obter frame
            frame = camera.get_frame()
            if frame is None:
                continue
            
            frame_count += 1
            
            # Detectar faces
            faces = detector.detect_faces(frame)
            
            # Desenhar detecções
            frame_with_detections = draw_face_detections(frame.copy(), faces)
            
            # Adicionar informações na tela
            fps = frame_count / (time.time() - start_time)
            info_text = f"FPS: {fps:.1f} | Faces: {len(faces)}"
            cv2.putText(frame_with_detections, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Mostrar frame
            cv2.imshow("A.R.G.O.S - Face Detection", frame_with_detections)
            
            # Verificar tecla de saída
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            
            # Mostrar estatísticas a cada 100 frames
            if frame_count % 100 == 0:
                stats = detector.get_detection_stats()
                print(f"📊 Frame {frame_count}: {stats['total_faces_detected']} faces detectadas")
    
    except KeyboardInterrupt:
        print("\n⏹️  Interrompido pelo usuário")
    
    except Exception as e:
        print(f"❌ Erro: {e}")
    
    finally:
        # Limpar recursos
        camera.stop()
        cv2.destroyAllWindows()
        print("✅ Recursos liberados")

if __name__ == "__main__":
    real_time_face_detection()
