# Architektura

## Cel

System ma działać na mieszanych wejściach: telefon, binder, koszulki, refleksy, karty angielskie i japońskie, jedna lub wiele kart w kadrze.

## Pipeline

```text
raw image
  ↓
Detector
  ├── YOLO segmentation / OBB, jeśli są wagi
  └── Classical fallback, jeśli wag jeszcze nie ma
  ↓
Quad + optional mask
  ↓
Perspective rectification
  ↓
Crop quality metrics
  ↓
OCR on title/bottom collector region
  ↓
Embedding retrieval
  ↓
OCR rerank
  ↓
JSON result + debug assets
```

## Lokalizacja

Docelowo używamy segmentacji jednej klasy `pokemon_card`. Maska jest lepsza niż bounding box, bo pozwala stabilniej wyciągnąć cztery narożniki przy perspektywie i kartach w koszulkach.

Fallback OpenCV służy do:

- szybkiego MVP,
- generowania pierwszych cropów,
- bootstrapu anotacji,
- backupu, gdy model nie zadziała.

## Rozpoznawanie

Rozpoznawanie nie jest klasyfikatorem z tysiącami klas. Jest to retrieval:

- każda referencyjna karta ma embedding,
- crop z telefonu ma embedding,
- system szuka najbliższych kart w indeksie,
- OCR numeru kolekcjonerskiego i nazwy poprawia ranking.

## Dlaczego tak

Zmiana katalogu kart nie wymaga trenowania detektora. Detektor zna tylko klasę `pokemon_card`, a katalog aktualizuje się przez pobranie nowych obrazów referencyjnych i przebudowanie indeksu.
