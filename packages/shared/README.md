# @argos/shared

Tipos TypeScript compartilhados para o projeto A.R.G.O.S.

## Estrutura

```
packages/shared/
├── src/
│   ├── types.ts      # Definições de tipos principais
│   └── index.ts      # Exports principais
├── package.json
└── tsconfig.json
```

## Tipos Disponíveis

### Detecção de Objetos

- `BoundingBox` - Coordenadas de objetos detectados
- `DetectedObject` - Objetos detectados com confiança e tracking
- `WebSocketEvent` - Eventos de comunicação real-time

### Configuração

- `DetectionConfig` - Opções de configuração de detecção
- `CameraStatus` - Status do serviço de câmera

### API

- `ApiResponse<T>` - Resposta padrão da API
- `HealthResponse` - Resposta de health check

## Uso

```typescript
import { DetectedObject, WebSocketEvent } from "@argos/shared";

// Ou importar tipos específicos
import { BoundingBox } from "@argos/shared/types";
```

## Compatibilidade

Os tipos são projetados para serem compatíveis com:

- **Frontend**: React/TypeScript
- **Backend**: Python/Pydantic (via schemas correspondentes)
- **WebSocket**: Comunicação real-time
- **API REST**: Endpoints padronizados
