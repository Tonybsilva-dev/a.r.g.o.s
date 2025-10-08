"""
Exemplo de integração YOLODetector + CameraService
Demonstra detecção de objetos em tempo real
"""

import sys
import os
import time
import cv2
import numpy as np

# Adicionar o diretório pai ao path para importar módulos
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from detector.camera_service import CameraService, CameraConfig
from detector.objects_yolo import YOLODetector, YOLOConfig


def draw_object_detections(frame, objects):
    """Desenha bounding boxes dos objetos detectados"""
    for i, obj in enumerate(objects):
        x, y, w, h = obj.bounding_box

        # Cores diferentes para diferentes tipos de objetos
        if obj.class_name == "person":
            color = (0, 255, 0)  # Verde para pessoas
        elif obj.class_name in ["car", "truck", "bus", "motorcycle", "bicycle"]:
            color = (255, 0, 0)  # Azul para veículos
        else:
            color = (0, 0, 255)  # Vermelho para outros objetos

        # Desenhar retângulo
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        # Desenhar label com classe e confiança
        label = f"{obj.class_name}: {obj.confidence:.2f}"
        cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Desenhar centro do objeto
        center_x, center_y = obj.center
        cv2.circle(frame, (center_x, center_y), 3, color, -1)

    return frame


def real_time_object_detection():
    """Detecção de objetos em tempo real"""
    print("🚀 Iniciando detecção de objetos em tempo real")
    print("Pressione 'q' para sair")

    # Configurar câmera
    camera_config = CameraConfig(
        camera_index=0, width=640, height=480, fps=15  # FPS moderado para YOLO
    )

    # Configurar YOLO
    yolo_config = YOLOConfig(
        confidence_threshold=0.5,
        nms_threshold=0.4,
        enable_person_detection=True,
        enable_vehicle_detection=True,
        enable_object_detection=True,
    )

    # Inicializar serviços
    camera = CameraService(camera_config)
    detector = YOLODetector(yolo_config)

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

            # Detectar objetos
            objects = detector.detect_objects(frame)

            # Desenhar detecções
            frame_with_detections = draw_object_detections(frame.copy(), objects)

            # Adicionar informações na tela
            fps = frame_count / (time.time() - start_time)
            info_text = f"FPS: {fps:.1f} | Objetos: {len(objects)}"
            cv2.putText(
                frame_with_detections,
                info_text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            # Mostrar estatísticas por tipo
            person_count = sum(1 for obj in objects if obj.class_name == "person")
            vehicle_count = sum(
                1
                for obj in objects
                if obj.class_name in ["car", "truck", "bus", "motorcycle", "bicycle"]
            )
            other_count = len(objects) - person_count - vehicle_count

            stats_text = f"Pessoas: {person_count} | Veículos: {vehicle_count} | Outros: {other_count}"
            cv2.putText(
                frame_with_detections,
                stats_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            # Mostrar frame
            cv2.imshow("A.R.G.O.S - Object Detection", frame_with_detections)

            # Verificar tecla de saída
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

            # Mostrar estatísticas a cada 100 frames
            if frame_count % 100 == 0:
                stats = detector.get_detection_stats()
                print(
                    f"📊 Frame {frame_count}: {stats['total_objects_detected']} objetos detectados"
                )

    except KeyboardInterrupt:
        print("\n⏹️  Interrompido pelo usuário")

    except Exception as e:
        print(f"❌ Erro: {e}")

    finally:
        # Limpar recursos
        camera.stop()
        cv2.destroyAllWindows()
        print("✅ Recursos liberados")


def demo_with_test_image():
    """Demo com imagem de teste"""
    print("🧪 Demo com imagem de teste")

    # Configurar detector
    detector = YOLODetector()

    # Criar imagem de teste
    test_img, expected_objects = create_test_image_with_objects()

    print(f"📸 Imagem de teste: {test_img.shape}")
    print(f"🎯 Objetos esperados: {len(expected_objects)}")

    # Detectar objetos
    objects = detector.detect_objects(test_img)

    print(f"📦 Objetos detectados: {len(objects)}")

    # Desenhar detecções
    frame_with_detections = draw_object_detections(test_img.copy(), objects)

    # Mostrar resultado
    cv2.imshow("Teste - Detecção de Objetos", frame_with_detections)
    print("Pressione qualquer tecla para continuar...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def create_test_image_with_objects():
    """Cria uma imagem de teste com objetos simulados"""
    # Criar imagem base
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    img.fill(128)  # Fundo cinza

    # Desenhar objetos simulados
    objects = []

    # Pessoa simulada
    person_x, person_y = 100, 150
    person_w, person_h = 60, 120
    cv2.rectangle(
        img,
        (person_x, person_y),
        (person_x + person_w, person_y + person_h),
        (255, 255, 255),
        -1,
    )
    cv2.rectangle(
        img,
        (person_x, person_y),
        (person_x + person_w, person_y + person_h),
        (0, 0, 0),
        2,
    )

    # Cabeça
    cv2.circle(img, (person_x + person_w // 2, person_y + 20), 15, (200, 200, 200), -1)

    objects.append(("person", person_x, person_y, person_w, person_h))

    # Carro simulado
    car_x, car_y = 400, 200
    car_w, car_h = 120, 60
    cv2.rectangle(
        img, (car_x, car_y), (car_x + car_w, car_y + car_h), (100, 100, 255), -1
    )
    cv2.rectangle(img, (car_x, car_y), (car_x + car_w, car_y + car_h), (0, 0, 0), 2)

    # Rodas
    cv2.circle(img, (car_x + 20, car_y + car_h), 10, (0, 0, 0), -1)
    cv2.circle(img, (car_x + car_w - 20, car_y + car_h), 10, (0, 0, 0), -1)

    objects.append(("car", car_x, car_y, car_w, car_h))

    return img, objects


if __name__ == "__main__":
    print("🎯 Escolha o modo de demonstração:")
    print("1. Detecção em tempo real com câmera")
    print("2. Demo com imagem de teste")

    choice = input("Digite sua escolha (1 ou 2): ").strip()

    if choice == "1":
        real_time_object_detection()
    elif choice == "2":
        demo_with_test_image()
    else:
        print("❌ Escolha inválida")
