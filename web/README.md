# Plant Disease Detector web interface

This directory contains the ported React/Vite design from the supplied archive.
It is intentionally separate from the Python model and Flask application.

## Development

From the repository root, start Flask in one terminal:

```powershell
python -m app.app
```

Then start the frontend in another:

```powershell
cd web
npm install
npm run dev
```

Vite proxies `/predict`, `/precomputed`, `/health`, and `/heatmap` to Flask on
`http://127.0.0.1:5000`, so the frontend can use the existing API without a
separate CORS configuration.

## Deploy to Cloudflare Pages

Create a Pages project connected to this repository with these settings:

- **Root directory:** `web`
- **Build command:** `npm run build`
- **Build output directory:** `dist`
- **Node.js version:** 18 or newer

The checked-in `public/_redirects` file keeps client-side routes working on
refresh, and `public/_headers` adds basic browser security headers. No
Cloudflare adapter is required because this is a static Vite build.

The frontend is currently a static demonstration. The Python Flask inference
service is not deployable as part of Cloudflare Pages; host it separately and
configure the frontend/API integration with a public HTTPS endpoint when that
integration is added.

## Production shape

Build the frontend with `npm run build`. The generated `web/dist` can be served
by a web server, while Flask remains the model/API process. Keeping these as
separate processes is the recommended setup: `main.py` may supervise or launch
both for a demo, but the web UI should not load the model directly.
