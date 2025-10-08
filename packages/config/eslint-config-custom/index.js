import js from "@eslint/js";

/**
 * Custom ESLint configuration for A.R.G.O.S project
 * Base configuration with project-specific rules
 */

export const argosConfig = [
  js.configs.recommended,
  {
    rules: {
      // General rules
      "no-console": "warn",
      "prefer-const": "error",
      "no-var": "error",
      "no-unused-vars": "warn"
    }
  }
];

export default argosConfig;
