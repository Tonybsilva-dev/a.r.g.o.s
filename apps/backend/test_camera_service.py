#!/usr/bin/env python3
"""
Teste básico para CameraService
Verifica funcionalidades principais do serviço de câmera
"""

import sys
import os
import time
import numpy as np

# Adicionar o diretório pai ao path para importar módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector.camera_service import CameraService, CameraConfig

def test_camera_service():
    """Teste básico do CameraService"""
    print("🧪 Testando CameraService...")
    
    # Configuração de teste
    config = CameraConfig(
        camera_index=0,
        width=320,
        height=240,
        fps=15,
        buffer_size=1
    )
    
    # Criar instância do serviço
    camera = CameraService(config)
    
    try:
        print("📷 Iniciando câmera...")
        success = camera.start()
        
        if not success:
            print("❌ Falha ao iniciar câmera")
            return False
        
        print("✅ Câmera iniciada com sucesso")
        
        # Aguardar alguns frames
        print("⏳ Aguardando frames...")
        time.sleep(2)
        
        # Testar obtenção de frame
        frame = camera.get_frame()
        if frame is not None:
            print(f"✅ Frame obtido: {frame.shape}")
        else:
            print("❌ Nenhum frame disponível")
            return False
        
        # Testar informações da câmera
        info = camera.get_frame_info()
        print(f"📊 Informações da câmera: {info}")
        
        # Testar callback de frame
        frame_count = 0
        def frame_callback(frame):
            nonlocal frame_count
            frame_count += 1
            if frame_count % 10 == 0:
                print(f"📸 Frame callback #{frame_count}: {frame.shape}")
        
        camera.set_frame_callback(frame_callback)
        
        # Aguardar mais frames para testar callback
        print("⏳ Testando callback de frames...")
        time.sleep(3)
        
        print(f"📊 Total de frames recebidos via callback: {frame_count}")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro durante teste: {e}")
        return False
    
    finally:
        print("🛑 Parando câmera...")
        camera.stop()
        print("✅ Câmera parada")

def test_camera_context_manager():
    """Teste do context manager do CameraService"""
    print("\n🧪 Testando Context Manager...")
    
    config = CameraConfig(camera_index=0, width=160, height=120, fps=10)
    
    try:
        with CameraService(config) as camera:
            print("✅ Context manager iniciado")
            
            # Aguardar alguns frames
            time.sleep(1)
            
            frame = camera.get_frame()
            if frame is not None:
                print(f"✅ Frame no context manager: {frame.shape}")
            else:
                print("❌ Nenhum frame no context manager")
                return False
            
            info = camera.get_frame_info()
            print(f"📊 Info no context manager: {info}")
        
        print("✅ Context manager finalizado automaticamente")
        return True
        
    except Exception as e:
        print(f"❌ Erro no context manager: {e}")
        return False

def test_multiple_cameras():
    """Teste com múltiplas câmeras (se disponíveis)"""
    print("\n🧪 Testando múltiplas câmeras...")
    
    cameras = []
    
    try:
        # Tentar diferentes índices de câmera
        for i in range(3):
            config = CameraConfig(camera_index=i, width=160, height=120, fps=5)
            camera = CameraService(config)
            
            if camera.start():
                cameras.append(camera)
                print(f"✅ Câmera {i} iniciada")
            else:
                print(f"❌ Câmera {i} não disponível")
                camera.stop()
        
        if not cameras:
            print("❌ Nenhuma câmera disponível")
            return False
        
        # Aguardar frames de todas as câmeras
        time.sleep(2)
        
        for i, camera in enumerate(cameras):
            frame = camera.get_frame()
            if frame is not None:
                print(f"✅ Câmera {i}: frame {frame.shape}")
            else:
                print(f"❌ Câmera {i}: sem frame")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro no teste de múltiplas câmeras: {e}")
        return False
    
    finally:
        for camera in cameras:
            camera.stop()

if __name__ == "__main__":
    print("🚀 Iniciando testes do CameraService")
    print("=" * 50)
    
    # Executar testes
    tests = [
        ("Teste básico", test_camera_service),
        ("Context Manager", test_camera_context_manager),
        ("Múltiplas câmeras", test_multiple_cameras)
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
