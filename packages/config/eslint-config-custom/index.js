import { config } from "@argos/eslint-config/base";

/**
 * Custom ESLint configuration for A.R.G.O.S project
 * Extends base configuration with project-specific rules
 */
export const argosConfig = [
  ...config,
  {
    rules: {
      // TypeScript specific rules
      "@typescript-eslint/no-unused-vars": ["error", { "argsIgnorePattern": "^_" }],
      "@typescript-eslint/explicit-function-return-type": "off",
      "@typescript-eslint/explicit-module-boundary-types": "off",

      // React specific rules
      "react/prop-types": "off",
      "react/react-in-jsx-scope": "off",

      // General rules
      "no-console": "warn",
      "prefer-const": "error",
      "no-var": "error",

      // Import rules
      "import/order": [
        "error",
        {
          "groups": [
            "builtin",
            "external",
            "internal",
            "parent",
            "sibling",
            "index"
          ],
          "newlines-between": "always",
          "alphabetize": {
            "order": "asc",
            "caseInsensitive": true
          }
        }
      ]
    }
  }
];

export default argosConfig;
