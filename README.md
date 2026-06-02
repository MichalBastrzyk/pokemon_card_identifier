# Pokemon Card Identifier

Zaawansowany projekt do głównego celu: **wykryć kartę Pokémon na trudnym zdjęciu, wyprostować ją perspektywicznie, a następnie rozpoznać ją względem katalogu referencyjnego**.

To nie jest już tylko rysowanie zielonej ramki. Projekt jest podzielony na etapy produkcyjne:

1. **lokalizacja karty** – YOLO segmentation / OBB / klasyczny fallback OpenCV,
2. **refinement geometrii** – maska → cztery rogi → korekta linii → prostowanie,
3. **normalizacja cropa** – stały format karty, korekta perspektywy, próba auto-orientacji,
4. **kontrola jakości** – blur, glare, exposure,
5. **rozpoznawanie karty** – embedding retrieval po katalogu referencyjnym,
6. **OCR reranking** – numer kolekcjonerski i nazwa jako dodatkowy sygnał,
7. **API / CLI** – uruchamianie lokalnie, batchowo albo przez endpoint HTTP.

## Instalacja

Minimalnie:

```bash
uv sync
```

Z modelami ML:

```bash
uv sync --extra ml
```

Z OCR:

```bash
uv sync --extra ocr
```

Pełna wersja:

```bash
uv sync --extra all
```

## MVP bez YOLO segmentation

Najprostsza wersja projektu nie trenuje YOLO, nie robi OCR i nie rozpoznaje karty po katalogu. Robi tylko:

1. wykrycie karty klasycznym OpenCV,
2. wyprostowanie perspektywy,
3. zapis cropa, debug obrazu i metadanych JSON.

Uruchomienie:

```bash
uv sync
uv run pci predict --input data/raw --output data/mvp_output --config configs/mvp.yaml
```

Albo skrótem:

```bash
./scripts/mvp.sh
```

Wyniki MVP:

- `data/mvp_output/crops/` – wyprostowana karta,
- `data/mvp_output/debug/` – obraz z zaznaczoną ramką,
- `data/mvp_output/metadata/` – JSON z geometrią i jakością cropa.

Dla pojedynczego zdjęcia:

```bash
uv run pci predict --input data/raw/pikachu.png --output data/mvp_output --config configs/mvp.yaml
```

## Najszybszy start wersji pełniejszej

Wrzuć zdjęcia do `data/raw/`, a potem:

```bash
uv run pci bootstrap --input data/raw --output data/output
```

To użyje trybu `auto`: jeśli nie ma jeszcze wag YOLO, projekt uruchomi fallback OpenCV.

## Pełna predykcja

```bash
uv run pci predict --input data/raw --output data/output --config configs/default.yaml
```

Wyniki:

- `data/output/crops/` – wyprostowane karty,
- `data/output/debug/` – obrazy kontrolne z wykrytą geometrią,
- `data/output/metadata/` – JSON z quadami, jakością, OCR i kandydatami rozpoznania.

## Trening detektora YOLO segmentation

Najlepszy docelowy detektor to segmentacja jednej klasy: `pokemon_card`.

```bash
uv sync --extra ml
uv run pci train-detector --data datasets/pokemon_cards/data.yaml --model yolo26n-seg.pt --epochs 100 --imgsz 1024 --batch 8
```

Po treningu ustaw w `configs/default.yaml`:

```yaml
detector:
  mode: auto
  weights: runs/pokemon_cards_seg/weights/best.pt
```

## Budowa katalogu referencyjnego i indeksu

Dla katalogu English przez Pokemon TCG API:

```bash
uv sync --extra ml
uv run pci download-catalog --source pokemontcg --output-csv refs/cards.csv --images-dir refs/images --max-cards 500
uv run pci build-index --references-csv refs/cards.csv --index-dir index --embedder auto --backend auto
```

Dla TCGdex, np. japoński katalog:

```bash
uv run pci download-catalog --source tcgdex --language ja --output-csv refs/cards_ja.csv --images-dir refs/images --max-cards 500
uv run pci build-index --references-csv refs/cards_ja.csv --index-dir index --embedder auto --backend auto
```

## API

```bash
uv sync --extra api
uv run pci-api
```

Endpoint:

```text
POST /predict
```

z plikiem obrazu jako multipart upload.

## Struktura projektu

```text
src/pokemon_card_identifier/
├── cli.py                     # Typer CLI
├── api.py                     # FastAPI endpoint
├── pipeline.py                # pełny pipeline end-to-end
├── config.py                  # YAML config
├── data_models.py             # wspólne modele danych
├── vision/
│   ├── geometry.py            # quad, warp, IoU, edge support
│   ├── classical.py           # fallback OpenCV + GrabCut + line refinement
│   ├── orientation.py         # auto-orientacja cropa
│   └── quality.py             # blur, glare, exposure
├── detectors/
│   ├── yolo_detector.py       # YOLO segmentation / OBB wrapper
│   ├── classical_detector.py  # klasyczny fallback
│   └── ensemble.py            # auto detector
├── recognition/
│   ├── embedders.py           # DINO/timm + colorhash fallback
│   ├── vector_index.py        # FAISS / NumPy index
│   ├── index_builder.py       # budowa indeksu
│   ├── searcher.py            # wyszukiwanie kandydatów
│   └── rerank.py              # OCR reranking
├── catalog/
│   ├── pokemontcg.py          # Pokemon TCG API downloader
│   └── tcgdex.py              # TCGdex downloader
└── ocr/
    └── paddle_adapter.py      # PaddleOCR adapter
```

## Plan pracy na Twoich zdjęciach

1. Uruchom `pci bootstrap` na wszystkich raw zdjęciach.
2. Sprawdź `data/output/debug` i `data/output/crops`.
3. Oznacz raw zdjęcia w CVAT jako segmentację jednej klasy `pokemon_card`.
4. Wyeksportuj dataset YOLO segmentation do `datasets/pokemon_cards`.
5. Wytrenuj `pci train-detector`.
6. Zbuduj `refs/cards.csv` i indeks embeddingów.
7. Uruchom `pci predict`.
8. Analizuj błędy: osobno lokalizacja, osobno rozpoznawanie.

## Dlaczego nie jeden classifier?

Katalog kart jest za duży i zmienny. Model klasyfikacyjny z jedną klasą na każdą kartę szybko staje się trudny w utrzymaniu. Ten projekt lokalizuje kartę jednym detektorem, a tożsamość karty rozwiązuje przez retrieval z katalogu referencyjnego. Dzięki temu nowe karty dodajesz przez przebudowanie indeksu, a nie przez trenowanie całego klasyfikatora od nowa.
