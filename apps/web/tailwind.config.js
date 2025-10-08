/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './pages/**/*.{js,ts,jsx,tsx,mdx}',
    './components/**/*.{js,ts,jsx,tsx,mdx}',
    './app/**/*.{js,ts,jsx,tsx,mdx}',
    './src/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      colors: {
        argos: {
          primary: '#10b981', // emerald-500
          secondary: '#059669', // emerald-600
          accent: '#34d399', // emerald-400
          dark: '#064e3b', // emerald-900
          light: '#d1fae5', // emerald-100
        },
        detection: {
          face: '#3b82f6', // blue-500
          person: '#8b5cf6', // violet-500
          object: '#f59e0b', // amber-500
        }
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'bounce-slow': 'bounce 2s infinite',
      }
    },
  },
  plugins: [],
}
