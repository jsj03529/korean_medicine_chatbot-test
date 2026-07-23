import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/**/*.{js,ts,jsx,tsx,mdx}"
  ],
  theme: {
    extend: {
      boxShadow: {
        soft: "0 18px 60px rgba(18, 24, 38, 0.08)",
        lift: "0 10px 30px rgba(18, 24, 38, 0.10)"
      },
      colors: {
        clinical: {
          ink: "#1f2933",
          muted: "#657282",
          line: "#dde4ea",
          wash: "#f5f7f8",
          teal: "#137f7a",
          tealDark: "#0e625e",
          mint: "#dcefeb",
          amber: "#b7791f"
        }
      }
    }
  },
  plugins: []
};

export default config;
