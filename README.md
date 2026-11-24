# FairFace cGAN — synteza i interaktywna modyfikacja twarzy

Projekt generuje syntetyczne twarze przy pomocy warunkowego GAN (cGAN, styl DCGAN),
wytrenowanego na datasecie **FairFace** (folder `FairFace/` ze zrzutu ekranu Kaggle:
`train/`, `val/`, `train_labels.csv`, `val_labels.csv`).

Warunkowanie odbywa się na trzech cechach z etykiet FairFace: **płeć**, **grupa wiekowa**,
**rasa** — dzięki temu można potem sterować wygenerowaną twarzą i modyfikować jej cechy
interaktywnie, przy zachowaniu tego samego wektora szumu ("tożsamości").

## Pliki

- `dataset.py` — ładowanie obrazów i etykiet z FairFace do PyTorch `Dataset`
- `models.py` — architektura Generatora i Dyskryminatora (warunkowy DCGAN)
- `train.py` — pętla treningowa, zapisuje checkpointy i przykładowe obrazy
- `generate_interactive.py` — aplikacja Gradio do interaktywnej generacji/modyfikacji cech
- `analyze_fairface.py` — raport procentowego rozkładu etykiet FairFace

## Instalacja

```bash
pip install --break-system-packages torch torchvision pandas pillow tqdm gradio numpy
```

(Dla przyspieszenia treningu zalecane GPU z CUDA — trening na samym CPU będzie bardzo wolny.)

## Analiza rozkładu etykiet FairFace

Narzędzie analizuje pliki CSV w katalogu FairFace lub bezpośrednio w archiwum ZIP,
bez potrzeby rozpakowywania danych ani ładowania obrazów:

```bash
python analyze_fairface.py ./dataset.zip
python analyze_fairface.py /sciezka/do/FairFace --split train
python analyze_fairface.py ./dataset.zip --json-out raport.json
```

Domyślnie wyświetla osobne rozkłady dla `train` i `val`, w tym liczebności i procenty
etykiet płci (`gender`), wieku (`age`) oraz rasy (`race`). Brakujące etykiety są
uwzględniane jako „(brak danych)”. `White` jest kategorią rasy zapisaną w etykietach
FairFace; raport nie przekształca jej w kategorię „kaukaską” ani nie wyciąga wniosków
na podstawie samych obrazów.

## 1. Trening

```bash
python train.py --data_root /sciezka/do/FairFace --image_size 64 --epochs 30 --batch_size 128
```

- `--data_root` to folder `FairFace` zawierający `train/`, `val/`, `train_labels.csv`, `val_labels.csv`
  (dokładnie taki, jaki widać w Data Explorerze na zrzucie ekranu z Kaggle).
- Checkpointy trafiają do `./checkpoints/latest.pt`, przykładowe obrazy po każdej epoce do `./samples/`.
- Trening można wznowić: `--resume ./checkpoints/latest.pt`.
- Dla lepszej jakości (kosztem czasu treningu i VRAM) można ustawić `--image_size 128`.

### Wznowienie od konkretnego checkpointu

Podaj plik checkpointu przez `--resume` i ustaw `--epochs` na docelową epokę:

```bash
python train.py --data_root ./dataset.zip --image_size 64 --batch_size 128 \
  --epochs 30 --resume ./checkpoints/epoch_004.pt
```

Checkpoint `epoch_004.pt` zawiera stan po 4. epoce, więc trening rozpocznie się od epoki 5
i będzie kontynuowany do epoki 30. Analogicznie można użyć dowolnego pliku
`checkpoints/epoch_NNN.pt`; `latest.pt` wznawia od najnowszego zapisanego stanu.

Orientacyjnie: 64x64, batch 128, GPU klasy RTX — sensowne, rozpoznawalne twarze po
ok. 20–40 epokach (kilka godzin), pełna zbieżność cGAN może wymagać więcej.

## 2. Interaktywna generacja i modyfikacja cech

Po wytrenowaniu modelu:

```bash
python generate_interactive.py --checkpoint ./checkpoints/latest.pt
```

Otworzy się aplikacja Gradio (link lokalny w konsoli), gdzie można:

- wybrać **płeć / wiek / rasę** z list rozwijanych — twarz aktualizuje się natychmiast,
  z zachowaniem tej samej "bazowej tożsamości" (wektora szumu z),
- wylosować **zupełnie nową twarz** zaznaczając "Nowa losowa twarz",
- przesuwać suwak **interpolacji** między dwiema losowymi tożsamościami przy
  tych samych cechach demograficznych, obserwując płynne przejście twarzy,
- wygenerować i pobrać paczkę do 10 000 zdjęć o z góry wybranej płci, grupie wiekowej
  i rasie; ZIP zawiera obrazy PNG oraz plik `metadata.csv` z przypisanymi cechami.

## Uwagi etyczne i jakościowe

- Model uczy się rozkładu danych treningowych — jakość i różnorodność wygenerowanych
  twarzy zależy od jakości i balansu danych FairFace oraz długości treningu.
- To prosty DCGAN/cGAN dydaktyczny; dla dużo wyższej jakości (photorealistic) docelowo
  używa się architektur typu StyleGAN2/3 — struktura kodu (Generator/Discriminator/dataset)
  jest jednak analogiczna i można ją rozbudować.
