# Instrukcja anotacji datasetu

## Typ anotacji

Najlepiej: **segmentation polygon**.

Klasa:

```text
pokemon_card
```

## Zasady

1. Oznaczaj surowe zdjęcia, nie tylko wyprostowane cropy.
2. Oznacz widoczny obrys karty albo koszulki, jeśli karta jest w przezroczystej koszulce i jej właściwy brzeg jest niewidoczny.
3. Dla bindera oznacz każdą kartę osobno.
4. Nie oznaczaj całej strony bindera jako jednej karty.
5. Przy częściowo uciętej karcie oznacz tylko widoczny polygon.
6. W refleksach oznacz obrys fizycznej karty, nie obszar światła.

## Minimalne dane

- 100 zdjęć: pierwsza sensowna wersja,
- 300-500 zdjęć: dobra wersja na Twoje przypadki,
- 1000+ zdjęć: stabilniejsza produkcyjna wersja.

## Eksport

Eksportuj jako format YOLO segmentation:

```text
datasets/pokemon_cards/images/train
datasets/pokemon_cards/images/val
datasets/pokemon_cards/labels/train
datasets/pokemon_cards/labels/val
datasets/pokemon_cards/data.yaml
```
