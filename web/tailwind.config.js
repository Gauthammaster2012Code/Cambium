export default {
  content: [
  './index.html',
  './src/**/*.{js,ts,jsx,tsx}'
],
  theme: {
    extend: {
      colors: {
        paper: "var(--paper)",
        "paper-light": "var(--paper-light)",
        "paper-deep": "var(--paper-deep)",
        forest: "var(--forest)",
        rust: "var(--rust)",
        "rust-dark": "var(--rust-dark)",
        gold: "var(--gold)",
        "gold-dark": "var(--gold-dark)",
        ink: "var(--ink)",
      },
      fontFamily: {
        display: ["Fraunces", "serif"],
        body: ["Newsreader", "serif"],
        mono: ["IBM Plex Mono", "monospace"],
      },
    },
  },
  plugins: [],
}