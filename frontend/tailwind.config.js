/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        darkBg: '#07090f',
        surface: '#0f1117',
        surfaceElevated: '#161b27',
        customBorder: '#1e2535',
        accentBlue: '#2563eb',
        accentGreen: '#059669',
        accentAmber: '#d97706',
        accentRed: '#dc2626',
        textPrimary: '#e2e8f0',
        textSecondary: '#64748b',
      },
    },
  },
  plugins: [],
}
