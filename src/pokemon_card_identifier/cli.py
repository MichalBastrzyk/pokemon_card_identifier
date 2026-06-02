from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich import print
from rich.table import Table

from pokemon_card_identifier.catalog import pokemontcg, tcgdex
from pokemon_card_identifier.config import load_config
from pokemon_card_identifier.detectors.yolo_detector import export_yolo, train_yolo_seg
from pokemon_card_identifier.pipeline import PokemonCardPipeline
from pokemon_card_identifier.recognition.index_builder import build_reference_index
from pokemon_card_identifier.utils.io import iter_images

app = typer.Typer(help="Pokemon Card Identifier CLI")


@app.command()
def bootstrap(
    input: Path = typer.Option(Path("data/raw"), "--input", "-i", help="Image or folder."),
    output: Path = typer.Option(Path("data/output"), "--output", "-o", help="Output folder."),
    config: Optional[Path] = typer.Option(Path("configs/default.yaml"), "--config", "-c"),
) -> None:
    """Detect and rectify with auto mode. Works before a trained YOLO model exists."""
    cfg = load_config(config if config and config.exists() else None)
    cfg.detector.mode = "auto"
    cfg.recognition.enabled = False
    cfg.ocr.enabled = False
    pipeline = PokemonCardPipeline(cfg)
    images = iter_images(input)
    if not images:
        raise typer.Exit(f"No images found: {input}")
    for image_path in images:
        result = pipeline.process_image(image_path, output)
        print(f"[green]OK[/green] {image_path} -> {len(result.detections)} detection(s)")


@app.command()
def predict(
    input: Path = typer.Option(Path("data/raw"), "--input", "-i"),
    output: Path = typer.Option(Path("data/output"), "--output", "-o"),
    config: Optional[Path] = typer.Option(Path("configs/default.yaml"), "--config", "-c"),
) -> None:
    """Full pipeline: detect, rectify, OCR if enabled, and retrieve candidates if index exists."""
    pipeline = PokemonCardPipeline.from_config_file(config if config and config.exists() else None)
    images = iter_images(input)
    if not images:
        raise typer.Exit(f"No images found: {input}")
    table = Table(title="Prediction summary")
    table.add_column("Image")
    table.add_column("Detections")
    table.add_column("Top match")
    for image_path in images:
        result = pipeline.process_image(image_path, output)
        top = "-"
        if result.matches and result.matches[0]:
            m = result.matches[0][0]
            top = f"{m.card.name} ({m.final_score:.3f})"
        table.add_row(image_path.name, str(len(result.detections)), top)
    print(table)


@app.command("train-detector")
def train_detector(
    data: Path = typer.Option(Path("datasets/pokemon_cards/data.yaml"), "--data"),
    model: str = typer.Option("yolo26n-seg.pt", "--model"),
    epochs: int = typer.Option(100, "--epochs"),
    imgsz: int = typer.Option(1024, "--imgsz"),
    batch: int = typer.Option(8, "--batch"),
    device: Optional[str] = typer.Option(None, "--device"),
) -> None:
    """Train a single-class instance-segmentation detector."""
    train_yolo_seg(data, model_name=model, epochs=epochs, image_size=imgsz, batch=batch, device=device)


@app.command("export-detector")
def export_detector(
    weights: Path = typer.Option(..., "--weights"),
    fmt: str = typer.Option("onnx", "--format"),
    imgsz: int = typer.Option(1024, "--imgsz"),
) -> None:
    """Export trained detector for deployment."""
    export_yolo(weights, fmt=fmt, imgsz=imgsz)


@app.command("download-catalog")
def download_catalog(
    source: str = typer.Option("pokemontcg", "--source", help="pokemontcg or tcgdex"),
    output_csv: Path = typer.Option(Path("refs/cards.csv"), "--output-csv"),
    images_dir: Path = typer.Option(Path("refs/images"), "--images-dir"),
    language: str = typer.Option("en", "--language"),
    query: Optional[str] = typer.Option(None, "--query", help="PokemonTCG API query, e.g. set.id:sv1"),
    max_cards: Optional[int] = typer.Option(None, "--max-cards"),
) -> None:
    """Download catalog metadata and reference card images."""
    if source == "pokemontcg":
        path = pokemontcg.build_reference_csv(output_csv, images_dir, query=query, max_cards=max_cards)
    elif source == "tcgdex":
        path = tcgdex.build_reference_csv(output_csv, images_dir, language=language, max_cards=max_cards)
    else:
        raise typer.BadParameter("source must be pokemontcg or tcgdex")
    print(f"[green]Catalog saved:[/green] {path}")


@app.command("build-index")
def build_index(
    references_csv: Path = typer.Option(Path("refs/cards.csv"), "--references-csv"),
    index_dir: Path = typer.Option(Path("index"), "--index-dir"),
    embedder: str = typer.Option("auto", "--embedder"),
    backend: str = typer.Option("auto", "--backend"),
) -> None:
    """Build visual retrieval index from reference card images."""
    index_path = build_reference_index(references_csv, index_dir, embedder_name=embedder, backend=backend)
    print(f"[green]Index saved:[/green] {index_path}")


@app.command("show-result")
def show_result(path: Path) -> None:
    """Pretty print a saved metadata result JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    print_json = json.dumps(data, ensure_ascii=False, indent=2)
    print(print_json)


@app.command("select-hard-examples")
def select_hard_examples_cmd(
    metadata_dir: Path = typer.Option(Path("data/output/metadata"), "--metadata-dir"),
    output_csv: Path = typer.Option(Path("data/output/hard_examples.csv"), "--output-csv"),
    max_items: int = typer.Option(200, "--max-items"),
) -> None:
    """Select difficult images for the next annotation/training iteration."""
    from pokemon_card_identifier.active_learning import select_hard_examples

    path = select_hard_examples(metadata_dir, output_csv, max_items=max_items)
    print(f"[green]Hard examples saved:[/green] {path}")


if __name__ == "__main__":
    app()
