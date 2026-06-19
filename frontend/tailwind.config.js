/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        engaged: "#22c55e",
        interested: "#3b82f6",
        bored: "#6b7280",
        uncomfortable: "#f97316",
      },
    },
  },
  plugins: [],
};
