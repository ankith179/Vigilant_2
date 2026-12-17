try:
    from fastapi import FastAPI
except ImportError:  # API is optional, core runs without FastAPI
    FastAPI = None

if FastAPI:
    app = FastAPI(title="Vigilant")

    @app.get("/health")
    def health():
        return {"status": "ok", "target": "95% exact-match, not reached yet"}
else:
    app = None
