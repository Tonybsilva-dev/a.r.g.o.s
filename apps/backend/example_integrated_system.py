"""
Exemplo de integração completa: Face Detection + Recognition + Object Tracking
Demonstra o sistema completo de detecção, reconhecimento e tracking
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
from detector.objects_yolo import YOLODetector, YOLOConfig
from detector.recognition import FaceRecognitionService, ObjectTracker

def create_synthetic_face_images(name: str, count: int = 15) -> list:
    """Cria imagens sintéticas de faces para teste"""
    faces = []
    
    for i in range(count):
        # Criar imagem base
        face_img = np.zeros((100, 100, 3), dtype=np.uint8)
        face_img.fill(128)  # Fundo cinza
        
        # Variações na face para simular diferentes poses/iluminações
        variation = i * 10
        
        # Face oval
        center = (50, 50)
        axes = (40 + variation//10, 50 + variation//10)
        cv2.ellipse(face_img, center, axes, 0, 0, 360, (200, 200, 200), -1)
        
        # Olhos
        cv2.circle(face_img, (35 + variation//20, 40), 5, (0, 0, 0), -1)
        cv2.circle(face_img, (65 - variation//20, 40), 5, (0, 0, 0), -1)
        
        # Nariz
        cv2.circle(face_img, (50, 55), 3, (150, 150, 150), -1)
        
        # Boca
        cv2.ellipse(face_img, (50, 70), (15, 8), 0, 0, 180, (100, 100, 100), 2)
        
        faces.append(face_img)
    
    return faces

def draw_detections_and_tracks(frame, faces, objects, tracks):
    """Desenha detecções e tracks no frame"""
    
    # Desenhar faces detectadas
    for face in faces:
        x, y, w, h = face.bounding_box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"Face: {face.confidence:.2f}", (x, y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Desenhar objetos detectados
    for obj in objects:
        x, y, w, h = obj.bounding_box
        
        # Cores diferentes para diferentes tipos
        if obj.class_name == "person":
            color = (255, 0, 0)  # Azul para pessoas
        elif obj.class_name in ["car", "truck", "bus"]:
            color = (0, 0, 255)  # Vermelho para veículos
        else:
            color = (255, 255, 0)  # Ciano para outros
        
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{obj.class_name}: {obj.confidence:.2f}", (x, y - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Desenhar tracks
    for track in tracks:
        x, y, w, h = track.bounding_box
        
        # Cor baseada no tipo de objeto
        if track.class_name == "person":
            color = (0, 255, 255)  # Amarelo para tracks de pessoas
        else:
            color = (255, 0, 255)  # Magenta para outros tracks
        
        # Desenhar bounding box do track
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)
        
        # Desenhar ID do track
        cv2.putText(frame, f"Track {track.track_id}", (x, y - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Desenhar nome reconhecido se disponível
        if track.recognized_name:
            cv2.putText(frame, track.recognized_name, (x, y + h + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Desenhar histórico do track (trail)
        if len(track.history) > 1:
            for i in range(1, len(track.history)):
                prev_x, prev_y, prev_w, prev_h = track.history[i-1]
                curr_x, curr_y, curr_w, curr_h = track.history[i]
                
                prev_center = (prev_x + prev_w//2, prev_y + prev_h//2)
                curr_center = (curr_x + curr_w//2, curr_y + curr_h//2)
                
                cv2.line(frame, prev_center, curr_center, color, 2)
    
    return frame

def integrated_detection_demo():
    """Demo integrado de detecção, reconhecimento e tracking"""
    print("🚀 Iniciando demo integrado de detecção, reconhecimento e tracking")
    print("Pressione 'q' para sair")
    
    # Configurar câmera
    camera_config = CameraConfig(
        camera_index=0,
        width=640,
        height=480,
        fps=15
    )
    
    # Configurar detectores
    face_config = FaceDetectionConfig(
        method="haar",
        haar_scale_factor=1.1,
        haar_min_neighbors=5
    )
    
    yolo_config = YOLOConfig(
        confidence_threshold=0.5,
        nms_threshold=0.4,
        enable_person_detection=True,
        enable_vehicle_detection=True
    )
    
    # Inicializar serviços
    camera = CameraService(camera_config)
    face_detector = FaceDetector(face_config)
    yolo_detector = YOLODetector(yolo_config)
    recognition_service = FaceRecognitionService()
    object_tracker = ObjectTracker()
    
    # Adicionar pessoas conhecidas para reconhecimento
    print("📚 Preparando dados de reconhecimento...")
    
    # Criar faces sintéticas para demonstração
    faces_joao = create_synthetic_face_images("João", 12)
    faces_maria = create_synthetic_face_images("Maria", 12)
    
    try:
        joao_id = recognition_service.add_person("João", faces_joao)
        maria_id = recognition_service.add_person("Maria", faces_maria)
        print(f"✅ Pessoas adicionadas: João (ID: {joao_id}), Maria (ID: {maria_id})")
    except Exception as e:
        print(f"⚠️  Erro ao adicionar pessoas: {e}")
    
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
            detected_faces = face_detector.detect_faces(frame)
            
            # Detectar objetos
            detected_objects = yolo_detector.detect_objects(frame)
            
            # Reconhecer faces detectadas
            recognized_faces = []
            for face in detected_faces:
                x, y, w, h = face.bounding_box
                face_roi = frame[y:y+h, x:x+w]
                
                if face_roi.size > 0:
                    recognized = recognition_service.recognize_face(face_roi)
                    if recognized:
                        recognized_faces.append(recognized)
            
            # Preparar detecções para tracking
            detections = []
            
            # Adicionar faces como detecções de "person"
            for face in detected_faces:
                detections.append(("person", face.bounding_box, face.confidence))
            
            # Adicionar objetos detectados
            for obj in detected_objects:
                detections.append((obj.class_name, obj.bounding_box, obj.confidence))
            
            # Atualizar tracks
            tracks = object_tracker.update_tracks(detections)
            
            # Associar reconhecimentos com tracks
            for track in tracks:
                if track.class_name == "person":
                    # Procurar face reconhecida próxima
                    track_x, track_y, track_w, track_h = track.bounding_box
                    track_center = (track_x + track_w//2, track_y + track_h//2)
                    
                    for recognized in recognized_faces:
                        # Simular associação baseada em proximidade
                        # Em implementação real, seria mais sofisticado
                        track.recognized_name = recognized.person_name
                        break
            
            # Desenhar tudo no frame
            frame_with_detections = draw_detections_and_tracks(
                frame.copy(), detected_faces, detected_objects, tracks
            )
            
            # Adicionar informações na tela
            fps = frame_count / (time.time() - start_time)
            info_text = f"FPS: {fps:.1f} | Faces: {len(detected_faces)} | Objetos: {len(detected_objects)} | Tracks: {len(tracks)}"
            cv2.putText(frame_with_detections, info_text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Mostrar frame
            cv2.imshow("A.R.G.O.S - Sistema Integrado", frame_with_detections)
            
            # Verificar tecla de saída
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            
            # Mostrar estatísticas a cada 100 frames
            if frame_count % 100 == 0:
                face_stats = face_detector.get_detection_stats()
                yolo_stats = yolo_detector.get_detection_stats()
                track_stats = object_tracker.get_tracking_stats()
                
                print(f"📊 Frame {frame_count}:")
                print(f"  - Faces detectadas: {face_stats['total_faces_detected']}")
                print(f"  - Objetos detectados: {yolo_stats['total_objects_detected']}")
                print(f"  - Tracks ativos: {track_stats['active_tracks']}")
    
    except KeyboardInterrupt:
        print("\n⏹️  Interrompido pelo usuário")
    
    except Exception as e:
        print(f"❌ Erro: {e}")
    
    finally:
        # Limpar recursos
        camera.stop()
        cv2.destroyAllWindows()
        print("✅ Recursos liberados")

def demo_with_test_data():
    """Demo com dados de teste"""
    print("🧪 Demo com dados de teste")
    
    # Configurar serviços
    face_detector = FaceDetector()
    yolo_detector = YOLODetector()
    recognition_service = FaceRecognitionService()
    object_tracker = ObjectTracker()
    
    # Criar frame de teste
    test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    test_frame.fill(128)
    
    # Desenhar objetos simulados
    cv2.rectangle(test_frame, (100, 100), (150, 180), (255, 255, 255), -1)  # Pessoa
    cv2.rectangle(test_frame, (300, 200), (400, 250), (100, 100, 255), -1)  # Carro
    
    print("📸 Frame de teste criado")
    
    # Simular detecções
    faces = face_detector.detect_faces(test_frame)
    objects = yolo_detector.detect_objects(test_frame)
    
    print(f"👤 Faces detectadas: {len(faces)}")
    print(f"📦 Objetos detectados: {len(objects)}")
    
    # Simular tracking
    detections = []
    for face in faces:
        detections.append(("person", face.bounding_box, face.confidence))
    for obj in objects:
        detections.append((obj.class_name, obj.bounding_box, obj.confidence))
    
    tracks = object_tracker.update_tracks(detections)
    print(f"🎯 Tracks criados: {len(tracks)}")
    
    # Desenhar resultado
    frame_with_detections = draw_detections_and_tracks(
        test_frame.copy(), faces, objects, tracks
    )
    
    cv2.imshow("Teste - Sistema Integrado", frame_with_detections)
    print("Pressione qualquer tecla para continuar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("🎯 Escolha o modo de demonstração:")
    print("1. Demo integrado com câmera")
    print("2. Demo com dados de teste")
    
    choice = input("Digite sua escolha (1 ou 2): ").strip()
    
    if choice == "1":
        integrated_detection_demo()
    elif choice == "2":
        demo_with_test_data()
    else:
        print("❌ Escolha inválida")
