/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        bored: "#6b7280",
        engaged: "#22c55e",
        uncomfortable: "#f97316",
        interested: "#3b82f6",
      },
    },
  },
  plugins: [],
};
