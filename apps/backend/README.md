# A.R.G.O.S Backend

Este diretório contém a aplicação FastAPI para o projeto A.R.G.O.S. É responsável por:

- Detecção de objetos e reconhecimento facial em tempo real usando OpenCV, YOLO e LBPH
- Comunicação WebSocket para eventos em tempo real
- Endpoints REST para controle e configuração
- Streaming de vídeo (MJPEG/WebRTC)

## Estrutura

```
apps/backend/
├── api.py              # Endpoints REST
├── ws.py               # Handlers WebSocket
├── video.py            # Lógica de streaming de vídeo
├── schemas.py          # Modelos Pydantic para validação
├── main.py             # Entry point da aplicação
├── requirements.txt    # Dependências Python
├── detector/           # Módulos de detecção
│   ├── camera_service.py  # Serviço de captura de câmera
│   ├── faces.py           # Detecção facial (Haar/DNN)
│   ├── people.py          # Detecção de pessoas (HOG/YOLO)
│   ├── objects_yolo.py    # Detecção multi-objetos (YOLO)
│   └── recognition.py      # Reconhecimento facial (LBPH)
├── models/             # Modelos treinados
│   ├── haar_cascades/     # Cascatas Haar para faces
│   ├── yolo_weights/      # Pesos YOLO para objetos
│   └── lbph_models/       # Modelos LBPH para reconhecimento
├── dataset/            # Datasets para treinamento
│   ├── faces/            # Dataset de faces
│   └── objects/          # Dataset de objetos
└── saida/              # Diretório de saída
    ├── frames/           # Frames processados
    ├── logs/             # Logs do sistema
    └── results/          # Resultados de detecção
```

## Configuração Local

1. **Criar Ambiente Virtual:**

   ```bash
   cd apps/backend
   python3 -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   # ou
   .venv\Scripts\activate     # Windows
   ```

2. **Instalar Dependências:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Executar a Aplicação:**

   ```bash
   python main.py
   # ou
   uvicorn api:app --reload --host 0.0.0.0 --port 8000
   ```

## Tecnologias Principais

- **FastAPI**: Framework web de alta performance
- **Uvicorn**: Servidor ASGI
- **OpenCV**: Biblioteca de visão computacional
- **Pydantic**: Validação de dados e gerenciamento de configurações
- **WebSockets**: Comunicação bidirecional em tempo real
- **YOLO, LBPH**: Algoritmos de detecção e reconhecimento

## Endpoints da API

- `GET /` - Informações básicas da API
- `GET /health` - Status de saúde do serviço
- `GET /docs` - Documentação interativa (Swagger UI)
- `GET /api/config` - Configuração atual de detecção
- `POST /api/config` - Atualizar configuração
- `GET /api/stats` - Estatísticas de detecção
- `WS /ws` - WebSocket para eventos em tempo real
