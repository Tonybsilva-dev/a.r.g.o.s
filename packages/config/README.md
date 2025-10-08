# @argos/config

Configurações compartilhadas para o projeto A.R.G.O.S.

## Estrutura

```
packages/config/
├── eslint-config-custom/    # Configurações ESLint customizadas
├── tsconfig/                # Configurações TypeScript base
├── prettier-config-custom/  # Configurações Prettier customizadas
└── package.json
```

## Uso

### ESLint

```javascript
// eslint.config.js
import { argosConfig } from "@argos/config/eslint";

export default argosConfig;
```

### TypeScript

```json
// tsconfig.json
{
  "extends": "@argos/config/tsconfig"
}
```

### Prettier

```javascript
// prettier.config.js
module.exports = require("@argos/config/prettier");
```

## Configurações Incluídas

- **ESLint**: Regras customizadas para TypeScript e React
- **TypeScript**: Configuração base com paths e plugins
- **Prettier**: Formatação consistente com overrides por tipo de arquivo
