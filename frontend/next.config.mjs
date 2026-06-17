/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // The backend (Python/FastAPI) is the single source of truth for every number.
  // The frontend talks to it over a thin API; it never recomputes metrics.
  env: {
    NEXT_PUBLIC_BACKEND_URL: process.env.NEXT_PUBLIC_BACKEND_URL ?? "http://localhost:8000",
  },
};

export default nextConfig;
