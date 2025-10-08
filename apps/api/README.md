# A.R.G.O.S Backend API

Backend Python para o sistema A.R.G.O.S de detecção e reconhecimento multi-objetos em tempo real.

## Estrutura

```
apps/api/
├── argos_backend/          # Código principal do backend
│   ├── api/               # Endpoints REST
│   ├── ws/                # WebSocket handlers
│   ├── video/             # Streaming de vídeo (MJPEG/WebRTC)
│   ├── detector/          # Módulos de detecção
│   └── schemas/           # Schemas Pydantic
├── models/                # Modelos treinados (LBPH, YOLO, etc.)
├── dataset/               # Dataset para treinamento
└── saida/                 # Resultados e outputs
```

## Tecnologias

- **FastAPI** - Framework web assíncrono
- **OpenCV** - Processamento de imagem e visão computacional
- **Uvicorn** - Servidor ASGI
- **Pydantic** - Validação de dados
- **WebSocket** - Comunicação real-time

## Detecção Multi-Objetos

- **Faces**: Haar Cascade, DNN
- **Pessoas**: HOG, YOLO
- **Objetos**: YOLO (ultralytics)
- **Reconhecimento**: LBPH para faces
- **Tracking**: DeepSORT/SORT

## Comunicação

- **REST API**: Health, config, stats
- **WebSocket**: Eventos de detecção em tempo real
- **Video Stream**: MJPEG/WebRTC para transmissão de vídeo
