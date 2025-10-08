# A.R.G.O.S - Advanced Real-time Generic Object Surveillance

Sistema de detecção e reconhecimento multi-objetos em tempo real usando visão computacional avançada.

## Arquitetura

Este é um monorepo Turborepo que combina:
- **Backend Python**: FastAPI + OpenCV para detecção e reconhecimento
- **Frontend React**: Interface web moderna para visualização e controle
- **Comunicação Real-time**: WebSocket para eventos e MJPEG/WebRTC para vídeo

## Estrutura do Projeto

```
argos/
├── apps/
│   ├── api/                    # Backend Python (FastAPI)
│   │   ├── argos_backend/     # Código principal
│   │   │   ├── api/          # Endpoints REST
│   │   │   ├── ws/           # WebSocket handlers
│   │   │   ├── video/        # Streaming de vídeo
│   │   │   ├── detector/     # Módulos de detecção
│   │   │   └── schemas/      # Schemas Pydantic
│   │   ├── models/           # Modelos treinados (LBPH, YOLO)
│   │   ├── dataset/          # Dataset para treinamento
│   │   └── saida/            # Resultados e outputs
│   ├── web/                   # Frontend React (Next.js)
│   └── docs/                  # Documentação
├── packages/
│   ├── ui/                    # Componentes React compartilhados
│   ├── eslint-config/         # Configurações ESLint
│   └── typescript-config/     # Configurações TypeScript
└── docs/
    └── prd.txt               # Product Requirements Document
```

## Tecnologias

### Backend (Python)
- **FastAPI** - Framework web assíncrono
- **OpenCV** - Processamento de imagem e visão computacional
- **Uvicorn** - Servidor ASGI
- **Pydantic** - Validação de dados
- **Haar Cascade, DNN, YOLO** - Algoritmos de detecção
- **LBPH** - Reconhecimento facial
- **DeepSORT/SORT** - Tracking de objetos

### Frontend (React)
- **Next.js** - Framework React
- **TypeScript** - Tipagem estática
- **Zustand** - Gerenciamento de estado
- **Canvas/Overlay** - Visualização de detecções

### Infraestrutura
- **Turborepo** - Monorepo e build system
- **npm workspaces** - Gerenciamento de dependências
- **Docker Compose** - Containerização
- **WebSocket** - Comunicação real-time
- **MJPEG/WebRTC** - Streaming de vídeo

## Desenvolvimento

### Pré-requisitos
- Node.js >= 18
- Python >= 3.8
- npm

### Instalação
```bash
# Instalar dependências
npm install

# Executar desenvolvimento
npm run dev
```

### Scripts Disponíveis
```bash
npm run dev          # Desenvolvimento paralelo
npm run build        # Build de produção
npm run lint         # Linting
npm run qa           # Quality assurance
```

### QA e Qualidade
```bash
# Frontend
npm run qa

# Backend (quando implementado)
python -m pytest
black --check .
flake8 .
```

## Funcionalidades

### Detecção Multi-Objetos
- **Faces**: Haar Cascade, DNN
- **Pessoas**: HOG, YOLO
- **Objetos**: YOLO (ultralytics)
- **Reconhecimento**: LBPH para faces conhecidas
- **Tracking**: DeepSORT/SORT para seguimento consistente

### Comunicação Real-time
- **REST API**: Health, config, stats
- **WebSocket**: Eventos de detecção em tempo real
- **Video Stream**: MJPEG/WebRTC para transmissão de vídeo

### Interface Web
- Overlay visual de detecções
- Controles em tempo real
- Dashboard de métricas
- Configuração de parâmetros

## Documentação

- [PRD Completo](docs/prd.txt) - Especificação detalhada do projeto
- [Backend API](apps/api/README.md) - Documentação do backend Python

## Contribuição

Siga as diretrizes de desenvolvimento definidas em `.cursor/rules/dev_workflow.mdc`:
- Execute `npm run qa` antes de commits
- Use conventional commits
- Mantenha TODOs atualizados
- Siga os padrões de qualidade definidos
