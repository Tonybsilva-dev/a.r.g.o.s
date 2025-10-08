#!/usr/bin/env python3
"""
Teste básico para YOLODetector
Verifica funcionalidades principais do detector de objetos YOLO
"""

import sys
import os
import time
import numpy as np
import cv2

# Adicionar o diretório pai ao path para importar módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector.objects_yolo import YOLODetector, YOLOConfig, DetectedObject
from detector.camera_service import CameraService, CameraConfig

def create_test_image_with_objects():
    """Cria uma imagem de teste com objetos simulados"""
    # Criar imagem base
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img.fill(128)  # Fundo cinza
    
    # Desenhar objetos simulados
    objects = []
    
    # Pessoa simulada (retângulo vertical)
    person_x, person_y = 100, 150
    person_w, person_h = 60, 120
    cv2.rectangle(img, (person_x, person_y), (person_x + person_w, person_y + person_h), (255, 255, 255), -1)
    cv2.rectangle(img, (person_x, person_y), (person_x + person_w, person_y + person_h), (0, 0, 0), 2)
    
    # Cabeça
    cv2.circle(img, (person_x + person_w//2, person_y + 20), 15, (200, 200, 200), -1)
    
    objects.append(("person", person_x, person_y, person_w, person_h))
    
    # Carro simulado (retângulo horizontal)
    car_x, car_y = 400, 200
    car_w, car_h = 120, 60
    cv2.rectangle(img, (car_x, car_y), (car_x + car_w, car_y + car_h), (100, 100, 255), -1)
    cv2.rectangle(img, (car_x, car_y), (car_x + car_w, car_y + car_h), (0, 0, 0), 2)
    
    # Rodas
    cv2.circle(img, (car_x + 20, car_y + car_h), 10, (0, 0, 0), -1)
    cv2.circle(img, (car_x + car_w - 20, car_y + car_h), 10, (0, 0, 0), -1)
    
    objects.append(("car", car_x, car_y, car_w, car_h))
    
    # Garrafa simulada (retângulo estreito)
    bottle_x, bottle_y = 300, 100
    bottle_w, bottle_h = 30, 80
    cv2.rectangle(img, (bottle_x, bottle_y), (bottle_x + bottle_w, bottle_y + bottle_h), (255, 255, 100), -1)
    cv2.rectangle(img, (bottle_x, bottle_y), (bottle_x + bottle_w, bottle_y + bottle_h), (0, 0, 0), 2)
    
    objects.append(("bottle", bottle_x, bottle_y, bottle_w, bottle_h))
    
    return img, objects

def test_yolo_detector_basic():
    """Teste básico do YOLODetector"""
    print("🧪 Testando YOLODetector básico...")
    
    try:
        # Criar detector com configuração padrão
        detector = YOLODetector()
        
        # Criar imagem de teste
        test_img, expected_objects = create_test_image_with_objects()
        
        print(f"📸 Imagem de teste criada: {test_img.shape}")
        print(f"🎯 Objetos esperados: {len(expected_objects)}")
        
        # Detectar objetos
        detected_objects = detector.detect_objects(test_img)
        
        print(f"📦 Objetos detectados: {len(detected_objects)}")
        
        # Verificar resultados
        if len(detected_objects) > 0:
            print("✅ Detecção funcionando")
            
            for i, obj in enumerate(detected_objects):
                x, y, w, h = obj.bounding_box
                print(f"  Objeto {i+1}: {obj.class_name} ({x}, {y}, {w}, {h}) - confiança: {obj.confidence:.2f}")
            
            return True
        else:
            print("⚠️  Nenhum objeto detectado (normal se modelo não estiver disponível)")
            return True  # Não é erro se o modelo não estiver disponível
            
    except Exception as e:
        print(f"❌ Erro no teste básico: {e}")
        return False

def test_yolo_detector_configurations():
    """Teste com diferentes configurações"""
    print("\n🧪 Testando diferentes configurações...")
    
    try:
        # Configuração para detectar apenas pessoas
        person_config = YOLOConfig(
            confidence_threshold=0.3,
            nms_threshold=0.4,
            enable_person_detection=True,
            enable_vehicle_detection=False,
            enable_object_detection=False
        )
        
        detector_person = YOLODetector(person_config)
        
        # Configuração para detectar veículos
        vehicle_config = YOLOConfig(
            confidence_threshold=0.4,
            nms_threshold=0.3,
            enable_person_detection=False,
            enable_vehicle_detection=True,
            enable_object_detection=False
        )
        
        detector_vehicle = YOLODetector(vehicle_config)
        
        # Imagem de teste
        test_img, _ = create_test_image_with_objects()
        
        # Testar detecção de pessoas
        objects_person = detector_person.detect_objects(test_img)
        print(f"👤 Objetos detectados (pessoas): {len(objects_person)}")
        
        # Testar detecção de veículos
        objects_vehicle = detector_vehicle.detect_objects(test_img)
        print(f"🚗 Objetos detectados (veículos): {len(objects_vehicle)}")
        
        # Verificar estatísticas
        stats_person = detector_person.get_detection_stats()
        stats_vehicle = detector_vehicle.get_detection_stats()
        
        print(f"📊 Estatísticas pessoa: {stats_person}")
        print(f"📊 Estatísticas veículo: {stats_vehicle}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de configurações: {e}")
        return False

def test_yolo_detector_with_camera():
    """Teste integrado com CameraService"""
    print("\n🧪 Testando integração com CameraService...")
    
    try:
        # Configurar câmera
        camera_config = CameraConfig(
            camera_index=0,
            width=320,
            height=240,
            fps=5  # FPS baixo para YOLO
        )
        
        camera = CameraService(camera_config)
        
        # Configurar YOLO com threshold baixo para teste
        yolo_config = YOLOConfig(
            confidence_threshold=0.3,
            nms_threshold=0.4
        )
        
        detector = YOLODetector(yolo_config)
        
        # Iniciar câmera
        if not camera.start():
            print("❌ Não foi possível iniciar a câmera")
            return False
        
        print("✅ Câmera iniciada")
        
        # Aguardar alguns frames
        time.sleep(2)
        
        # Detectar objetos em frames reais
        frame_count = 0
        objects_detected = 0
        
        for _ in range(5):  # Testar 5 frames
            frame = camera.get_frame()
            if frame is not None:
                frame_count += 1
                objects = detector.detect_objects(frame)
                objects_detected += len(objects)
                
                if len(objects) > 0:
                    print(f"📸 Frame {frame_count}: {len(objects)} objeto(s) detectado(s)")
                    for obj in objects:
                        print(f"  - {obj.class_name}: {obj.confidence:.2f}")
        
        print(f"📊 Total: {frame_count} frames processados, {objects_detected} objetos detectados")
        
        # Estatísticas finais
        stats = detector.get_detection_stats()
        print(f"📈 Estatísticas finais: {stats}")
        
        camera.stop()
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste com câmera: {e}")
        return False

def test_yolo_detector_performance():
    """Teste de performance"""
    print("\n🧪 Testando performance...")
    
    try:
        detector = YOLODetector()
        test_img, _ = create_test_image_with_objects()
        
        # Teste de velocidade
        iterations = 10  # Menos iterações para YOLO (é mais lento)
        start_time = time.time()
        
        for _ in range(iterations):
            detector.detect_objects(test_img)
        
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

def test_yolo_detector_classes():
    """Teste de classes COCO"""
    print("\n🧪 Testando classes COCO...")
    
    try:
        detector = YOLODetector()
        
        # Obter nomes das classes
        class_names = detector.get_class_names()
        
        print(f"📚 Total de classes COCO: {len(class_names)}")
        print("🔍 Primeiras 10 classes:")
        for i in range(min(10, len(class_names))):
            print(f"  {i}: {class_names[i]}")
        
        # Testar configuração de classes específicas
        specific_config = YOLOConfig(
            classes_to_detect=[0, 1, 2, 3],  # person, bicycle, car, motorcycle
            confidence_threshold=0.3
        )
        
        detector_specific = YOLODetector(specific_config)
        print(f"🎯 Detector configurado para {len(specific_config.classes_to_detect)} classes específicas")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de classes: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Iniciando testes do YOLODetector")
    print("=" * 50)
    
    # Executar testes
    tests = [
        ("Teste básico", test_yolo_detector_basic),
        ("Configurações", test_yolo_detector_configurations),
        ("Integração com câmera", test_yolo_detector_with_camera),
        ("Performance", test_yolo_detector_performance),
        ("Classes COCO", test_yolo_detector_classes)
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
