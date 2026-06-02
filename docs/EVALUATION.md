# Ewaluacja

Mierz osobno trzy rzeczy.

## 1. Lokalizacja

- Czy karta została wykryta?
- Czy quad trafia w narożniki?
- Czy crop jest wyprostowany?

## 2. Jakość cropa

Metryki automatyczne:

- `blur` – wariancja Laplaciana,
- `glare` – udział jasnych, nisko-nasyconych pikseli,
- `exposure` – kara za clipping jasności.

## 3. Rozpoznanie

- top-1 accuracy,
- top-5 accuracy,
- skuteczność OCR numeru kolekcjonerskiego,
- błędy wariantów i języków.

Nie mieszaj tych metryk w jedną liczbę na początku. Najpierw popraw detektor, potem retrieval.
