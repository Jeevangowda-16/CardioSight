/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        primary: {
          50: '#e6f0ff',
          100: '#cce0ff',
          200: '#99c2ff',
          300: '#66a3ff',
          400: '#3385ff',
          500: '#0066ff',
          600: '#0052cc',
          700: '#003d99',
          800: '#002966',
          900: '#001433',
        },
        teal: {
          50: '#e6f9f9',
          100: '#ccf3f3',
          200: '#99e7e7',
          300: '#66dbdb',
          400: '#33cfcf',
          500: '#00c3c3',
          600: '#009c9c',
          700: '#007575',
          800: '#004e4e',
          900: '#002727',
        },
      },
    },
  },
  plugins: [],
}
