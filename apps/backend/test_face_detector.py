#!/usr/bin/env python3
"""
Teste básico para FaceDetector
Verifica funcionalidades principais do detector de faces
"""

import sys
import os
import time
import numpy as np
import cv2

# Adicionar o diretório pai ao path para importar módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector.faces import FaceDetector, FaceDetectionConfig, DetectedFace
from detector.camera_service import CameraService, CameraConfig

def create_test_image_with_faces():
    """Cria uma imagem de teste com faces simuladas"""
    # Criar imagem base
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img.fill(128)  # Fundo cinza
    
    # Desenhar faces simuladas (círculos)
    faces = []
    
    # Face 1 - centro
    center1 = (320, 240)
    radius1 = 80
    cv2.circle(img, center1, radius1, (255, 255, 255), -1)
    cv2.circle(img, center1, radius1, (0, 0, 0), 2)
    
    # Olhos
    cv2.circle(img, (center1[0] - 25, center1[1] - 20), 8, (0, 0, 0), -1)
    cv2.circle(img, (center1[0] + 25, center1[1] - 20), 8, (0, 0, 0), -1)
    
    # Boca
    cv2.ellipse(img, (center1[0], center1[1] + 20), (20, 10), 0, 0, 180, (0, 0, 0), 2)
    
    faces.append((center1[0] - radius1, center1[1] - radius1, radius1 * 2, radius1 * 2))
    
    # Face 2 - canto superior direito
    center2 = (500, 150)
    radius2 = 60
    cv2.circle(img, center2, radius2, (200, 200, 200), -1)
    cv2.circle(img, center2, radius2, (0, 0, 0), 2)
    
    # Olhos
    cv2.circle(img, (center2[0] - 20, center2[1] - 15), 6, (0, 0, 0), -1)
    cv2.circle(img, (center2[0] + 20, center2[1] - 15), 6, (0, 0, 0), -1)
    
    # Boca
    cv2.ellipse(img, (center2[0], center2[1] + 15), (15, 8), 0, 0, 180, (0, 0, 0), 2)
    
    faces.append((center2[0] - radius2, center2[1] - radius2, radius2 * 2, radius2 * 2))
    
    return img, faces

def test_face_detector_basic():
    """Teste básico do FaceDetector"""
    print("🧪 Testando FaceDetector básico...")
    
    try:
        # Criar detector com configuração padrão
        detector = FaceDetector()
        
        # Criar imagem de teste
        test_img, expected_faces = create_test_image_with_faces()
        
        print(f"📸 Imagem de teste criada: {test_img.shape}")
        print(f"🎯 Faces esperadas: {len(expected_faces)}")
        
        # Detectar faces
        detected_faces = detector.detect_faces(test_img)
        
        print(f"👤 Faces detectadas: {len(detected_faces)}")
        
        # Verificar resultados
        if len(detected_faces) > 0:
            print("✅ Detecção funcionando")
            
            for i, face in enumerate(detected_faces):
                x, y, w, h = face.bounding_box
                print(f"  Face {i+1}: ({x}, {y}, {w}, {h}) - confiança: {face.confidence:.2f}")
            
            return True
        else:
            print("❌ Nenhuma face detectada")
            return False
            
    except Exception as e:
        print(f"❌ Erro no teste básico: {e}")
        return False

def test_face_detector_configurations():
    """Teste com diferentes configurações"""
    print("\n🧪 Testando diferentes configurações...")
    
    try:
        # Configuração Haar
        haar_config = FaceDetectionConfig(
            method="haar",
            haar_scale_factor=1.05,
            haar_min_neighbors=3,
            haar_min_size=(20, 20)
        )
        
        detector_haar = FaceDetector(haar_config)
        
        # Configuração DNN (se disponível)
        dnn_config = FaceDetectionConfig(
            method="dnn",
            dnn_confidence_threshold=0.3,
            dnn_nms_threshold=0.4
        )
        
        detector_dnn = FaceDetector(dnn_config)
        
        # Imagem de teste
        test_img, _ = create_test_image_with_faces()
        
        # Testar Haar
        faces_haar = detector_haar.detect_faces(test_img)
        print(f"👤 Faces detectadas (Haar): {len(faces_haar)}")
        
        # Testar DNN
        faces_dnn = detector_dnn.detect_faces(test_img)
        print(f"👤 Faces detectadas (DNN): {len(faces_dnn)}")
        
        # Verificar estatísticas
        stats_haar = detector_haar.get_detection_stats()
        stats_dnn = detector_dnn.get_detection_stats()
        
        print(f"📊 Estatísticas Haar: {stats_haar}")
        print(f"📊 Estatísticas DNN: {stats_dnn}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de configurações: {e}")
        return False

def test_face_detector_with_camera():
    """Teste integrado com CameraService"""
    print("\n🧪 Testando integração com CameraService...")
    
    try:
        # Configurar câmera
        camera_config = CameraConfig(
            camera_index=0,
            width=320,
            height=240,
            fps=10
        )
        
        camera = CameraService(camera_config)
        detector = FaceDetector()
        
        # Iniciar câmera
        if not camera.start():
            print("❌ Não foi possível iniciar a câmera")
            return False
        
        print("✅ Câmera iniciada")
        
        # Aguardar alguns frames
        time.sleep(2)
        
        # Detectar faces em frames reais
        frame_count = 0
        faces_detected = 0
        
        for _ in range(10):  # Testar 10 frames
            frame = camera.get_frame()
            if frame is not None:
                frame_count += 1
                faces = detector.detect_faces(frame)
                faces_detected += len(faces)
                
                if len(faces) > 0:
                    print(f"📸 Frame {frame_count}: {len(faces)} face(s) detectada(s)")
        
        print(f"📊 Total: {frame_count} frames processados, {faces_detected} faces detectadas")
        
        # Estatísticas finais
        stats = detector.get_detection_stats()
        print(f"📈 Estatísticas finais: {stats}")
        
        camera.stop()
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste com câmera: {e}")
        return False

def test_face_detector_performance():
    """Teste de performance"""
    print("\n🧪 Testando performance...")
    
    try:
        detector = FaceDetector()
        test_img, _ = create_test_image_with_faces()
        
        # Teste de velocidade
        iterations = 50
        start_time = time.time()
        
        for _ in range(iterations):
            detector.detect_faces(test_img)
        
        end_time = time.time()
        total_time = end_time - start_time
        avg_time = total_time / iterations
        
        print(f"⏱️  {iterations} detecções em {total_time:.2f}s")
        print(f"📊 Tempo médio por detecção: {avg_time*1000:.2f}ms")
        print(f"📊 FPS teórico: {1/avg_time:.1f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de performance: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Iniciando testes do FaceDetector")
    print("=" * 50)
    
    # Executar testes
    tests = [
        ("Teste básico", test_face_detector_basic),
        ("Configurações", test_face_detector_configurations),
        ("Integração com câmera", test_face_detector_with_camera),
        ("Performance", test_face_detector_performance)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n🔍 {test_name}")
        print("-" * 30)
        result = test_func()
        results.append((test_name, result))
        print(f"{'✅ PASSOU' if result else '❌ FALHOU'}: {test_name}")
    
    # Resumo dos resultados
    print("\n" + "=" * 50)
    print("📊 RESUMO DOS TESTES")
    print("=" * 50)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASSOU" if result else "❌ FALHOU"
        print(f"{status}: {test_name}")
        if result:
            passed += 1
    
    print(f"\n🎯 Resultado: {passed}/{len(results)} testes passaram")
    
    if passed == len(results):
        print("🎉 Todos os testes passaram!")
        sys.exit(0)
    else:
        print("⚠️  Alguns testes falharam")
        sys.exit(1)
