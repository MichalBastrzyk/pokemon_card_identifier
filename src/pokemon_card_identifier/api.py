from __future__ import annotations

import tempfile
from pathlib import Path


def create_app():
    try:
        from fastapi import FastAPI, File, UploadFile
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Install API dependencies with: uv sync --extra api") from exc

    from pokemon_card_identifier.pipeline import PokemonCardPipeline

    app = FastAPI(title="Pokemon Card Identifier")
    pipeline = PokemonCardPipeline.from_config_file(Path("configs/default.yaml") if Path("configs/default.yaml").exists() else None)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)):
        suffix = Path(file.filename or "image.jpg").suffix or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
            content = await file.read()
            f.write(content)
            tmp_path = Path(f.name)
        try:
            result = pipeline.process_image(tmp_path, Path("data/api_output"))
            return result.to_dict()
        finally:
            tmp_path.unlink(missing_ok=True)

    return app


def main() -> None:
    try:
        import uvicorn
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("Install API dependencies with: uv sync --extra api") from exc
    uvicorn.run("pokemon_card_identifier.api:create_app", factory=True, host="0.0.0.0", port=8000, reload=False)
