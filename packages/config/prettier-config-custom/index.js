/**
 * Custom Prettier configuration for A.R.G.O.S project
 * Extends base configuration with project-specific formatting rules
 */
export default {
  // Base configuration
  semi: true,
  trailingComma: "es5",
  singleQuote: false,
  printWidth: 80,
  tabWidth: 2,
  useTabs: false,
  
  // Project-specific overrides
  endOfLine: "lf",
  quoteProps: "as-needed",
  bracketSpacing: true,
  bracketSameLine: false,
  arrowParens: "avoid",
  
  // File-specific configurations
  overrides: [
    {
      files: "*.json",
      options: {
        printWidth: 120,
      },
    },
    {
      files: "*.md",
      options: {
        printWidth: 100,
        proseWrap: "always",
      },
    },
    {
      files: "*.{yml,yaml}",
      options: {
        tabWidth: 2,
      },
    },
  ],
};
