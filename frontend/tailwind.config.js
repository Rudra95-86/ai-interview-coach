/** @type {import('tailwindcss').Config} */
export default {
  darkMode: 'class',
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#0A1628',
          900: '#0F1E36',
          800: '#172B4D',
          700: '#233858',
          600: '#334155',
          500: '#475569',
        },
        forest: {
          50: '#EEF6F1',
          100: '#D5EADD',
          200: '#AED5BF',
          500: '#24734D',
          600: '#1B5E3F',
          700: '#154A31',
          800: '#113B27',
          900: '#0D2E1E',
        },
        brand: {
          50: '#EFF6FF',
          100: '#DBEAFE',
          500: '#3B82F6',
          600: '#2563EB',
          700: '#1D4ED8',
          900: '#1E3A8A',
        },
        warm: {
          50: '#F8FAFC',
          100: '#EEF3FA',
          200: '#DCE4EF',
          300: '#CBD5E1',
        },
        surface: '#FFFFFF',
        background: '#F4F7FC',
        line: '#DCE4EF',
      },
      fontFamily: {
        sans: ['Inter', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
        display: ['Manrope', 'Inter', '-apple-system', 'BlinkMacSystemFont', 'sans-serif'],
      },
      boxShadow: {
        xs: '0 1px 2px 0 rgba(15, 30, 54, 0.04)',
        card: '0 1px 3px 0 rgba(15, 30, 54, 0.05), 0 1px 2px -1px rgba(15, 30, 54, 0.03)',
      },
    },
  },
  plugins: [],
}
