/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#090d16",
        panel: "#111827",
        surface: "#1a2234",
        accent: "#38bdf8",
      },
    },
  },
  plugins: [],
};
