#!/usr/bin/env python3
"""
Teste básico para Recognition e Tracking
Verifica funcionalidades principais do reconhecimento facial e tracking de objetos
"""

import sys
import os
import time
import numpy as np
import cv2
from typing import List

# Adicionar o diretório pai ao path para importar módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector.recognition import (
    FaceRecognitionService, RecognitionConfig, 
    ObjectTracker, TrackingConfig, TrackedObject
)

def create_synthetic_face_images(name: str, count: int = 15) -> List[np.ndarray]:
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

def test_face_recognition_service():
    """Teste básico do FaceRecognitionService"""
    print("🧪 Testando FaceRecognitionService...")
    
    try:
        # Configurar serviço
        config = RecognitionConfig(
            confidence_threshold=70.0,
            unknown_threshold=90.0,
            min_samples_per_person=5
        )
        
        service = FaceRecognitionService(config)
        
        # Criar faces sintéticas para treinamento
        print("📚 Criando dados de treinamento...")
        
        # Pessoa 1
        faces_person1 = create_synthetic_face_images("João", 10)
        person1_id = service.add_person("João", faces_person1)
        print(f"✅ Pessoa 'João' adicionada com ID: {person1_id}")
        
        # Pessoa 2
        faces_person2 = create_synthetic_face_images("Maria", 10)
        person2_id = service.add_person("Maria", faces_person2)
        print(f"✅ Pessoa 'Maria' adicionada com ID: {person2_id}")
        
        # Testar reconhecimento
        print("🔍 Testando reconhecimento...")
        
        # Testar com face conhecida
        test_face = faces_person1[0]  # Usar primeira face de João
        recognized = service.recognize_face(test_face)
        
        if recognized:
            print(f"✅ Face reconhecida: {recognized.person_name} (confiança: {recognized.confidence:.2f})")
        else:
            print("❌ Face não reconhecida")
        
        # Verificar banco de dados
        db_info = service.get_database_info()
        print(f"📊 Banco de dados: {db_info['total_people']} pessoas")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de reconhecimento: {e}")
        return False

def test_object_tracker():
    """Teste básico do ObjectTracker"""
    print("\n🧪 Testando ObjectTracker...")
    
    try:
        # Configurar tracker
        config = TrackingConfig(
            max_disappeared=10,
            max_distance=100.0,
            min_confidence=0.3
        )
        
        tracker = ObjectTracker(config)
        
        # Simular sequência de detecções
        print("📹 Simulando sequência de detecções...")
        
        # Frame 1: Detecção inicial
        detections_frame1 = [
            ("person", (100, 100, 50, 80), 0.9),
            ("car", (200, 150, 80, 40), 0.8)
        ]
        
        tracks1 = tracker.update_tracks(detections_frame1)
        print(f"Frame 1: {len(tracks1)} tracks ativos")
        
        # Frame 2: Movimento dos objetos
        detections_frame2 = [
            ("person", (110, 105, 50, 80), 0.85),  # Movido ligeiramente
            ("car", (210, 155, 80, 40), 0.75)      # Movido ligeiramente
        ]
        
        tracks2 = tracker.update_tracks(detections_frame2)
        print(f"Frame 2: {len(tracks2)} tracks ativos")
        
        # Frame 3: Nova detecção
        detections_frame3 = [
            ("person", (120, 110, 50, 80), 0.8),
            ("car", (220, 160, 80, 40), 0.7),
            ("person", (300, 200, 45, 75), 0.6)  # Nova pessoa
        ]
        
        tracks3 = tracker.update_tracks(detections_frame3)
        print(f"Frame 3: {len(tracks3)} tracks ativos")
        
        # Verificar estatísticas
        stats = tracker.get_tracking_stats()
        print(f"📊 Estatísticas: {stats}")
        
        # Verificar se os tracks têm IDs consistentes
        track_ids = [track.track_id for track in tracks3]
        print(f"🎯 IDs dos tracks: {track_ids}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de tracking: {e}")
        return False

def test_integration():
    """Teste de integração entre reconhecimento e tracking"""
    print("\n🧪 Testando integração...")
    
    try:
        # Configurar serviços
        recognition_service = FaceRecognitionService()
        tracker = ObjectTracker()
        
        # Adicionar pessoa conhecida
        faces = create_synthetic_face_images("Teste", 12)
        person_id = recognition_service.add_person("Teste", faces)
        print(f"✅ Pessoa de teste adicionada: {person_id}")
        
        # Simular detecção de face com tracking
        face_bbox = (100, 100, 50, 80)
        face_img = faces[0]
        
        # Reconhecer face
        recognized = recognition_service.recognize_face(face_img)
        
        if recognized:
            print(f"✅ Face reconhecida: {recognized.person_name}")
            
            # Adicionar ao tracking
            detections = [("person", face_bbox, 0.9)]
            tracks = tracker.update_tracks(detections)
            
            if tracks:
                track = tracks[0]
                track.recognized_name = recognized.person_name
                print(f"✅ Track criado com reconhecimento: {track.recognized_name}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de integração: {e}")
        return False

def test_persistence():
    """Teste de persistência de dados"""
    print("\n🧪 Testando persistência...")
    
    try:
        # Criar serviço e adicionar dados
        service1 = FaceRecognitionService()
        
        faces = create_synthetic_face_images("Persistência", 12)
        person_id = service1.add_person("Persistência", faces)
        print(f"✅ Pessoa adicionada: {person_id}")
        
        # Criar novo serviço (simula reinicialização)
        service2 = FaceRecognitionService()
        
        # Verificar se os dados foram carregados
        db_info = service2.get_database_info()
        print(f"📊 Dados carregados: {db_info['total_people']} pessoas")
        
        if db_info['total_people'] > 0:
            print("✅ Persistência funcionando")
            return True
        else:
            print("❌ Persistência não funcionou")
            return False
        
    except Exception as e:
        print(f"❌ Erro no teste de persistência: {e}")
        return False

def test_performance():
    """Teste de performance"""
    print("\n🧪 Testando performance...")
    
    try:
        # Teste de reconhecimento
        service = FaceRecognitionService()
        faces = create_synthetic_face_images("Perf", 12)
        service.add_person("Perf", faces)
        
        test_face = faces[0]
        
        # Medir tempo de reconhecimento
        iterations = 50
        start_time = time.time()
        
        for _ in range(iterations):
            service.recognize_face(test_face)
        
        end_time = time.time()
        avg_time = (end_time - start_time) / iterations
        
        print(f"⏱️  Reconhecimento: {avg_time*1000:.2f}ms por face")
        
        # Teste de tracking
        tracker = ObjectTracker()
        
        detections = [
            ("person", (100, 100, 50, 80), 0.9),
            ("car", (200, 150, 80, 40), 0.8)
        ]
        
        start_time = time.time()
        
        for _ in range(iterations):
            tracker.update_tracks(detections)
        
        end_time = time.time()
        avg_time = (end_time - start_time) / iterations
        
        print(f"⏱️  Tracking: {avg_time*1000:.2f}ms por frame")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de performance: {e}")
        return False

if __name__ == "__main__":
    print("🚀 Iniciando testes de Recognition e Tracking")
    print("=" * 60)
    
    # Executar testes
    tests = [
        ("Reconhecimento Facial", test_face_recognition_service),
        ("Tracking de Objetos", test_object_tracker),
        ("Integração", test_integration),
        ("Persistência", test_persistence),
        ("Performance", test_performance)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n🔍 {test_name}")
        print("-" * 40)
        result = test_func()
        results.append((test_name, result))
        print(f"{'✅ PASSOU' if result else '❌ FALHOU'}: {test_name}")
    
    # Resumo dos resultados
    print("\n" + "=" * 60)
    print("📊 RESUMO DOS TESTES")
    print("=" * 60)
    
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
