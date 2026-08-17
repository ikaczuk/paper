"""
dataset.py
----------
Ładowanie datasetu FairFace pobranego z Kaggle.

Oczekiwana struktura folderu (zgodna ze zrzutem ekranu z Kaggle):

    FairFace/
        train/                <- obrazy treningowe (86.7k plików)
        val/                  <- obrazy walidacyjne (11.0k plików)
        train_labels.csv
        val_labels.csv

Lub bezpośrednio z archiwum ZIP:

    FairFace.zip             <- zawierające folder FairFace/ z ww. strukturą
                               (archiwum będzie automatycznie rozpakowane)

Oryginalne kolumny w train_labels.csv / val_labels.csv (FairFace):
    file, age, gender, race, service_test

Przykład:
    file                        age     gender   race
    train/1.jpg                 3-9     Male     East Asian
"""

import os
import zipfile
import tempfile
import shutil
import atexit

import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset


# Kanoniczne listy kategorii FairFace (7-klasowa wersja "race").
# Jeśli w CSV pojawią się inne/dodatkowe wartości, zostaną doczytane automatycznie.
DEFAULT_AGE_BUCKETS = [
    "0-2", "3-9", "10-19", "20-29", "30-39", "40-49", "50-59", "60-69", "70+"
]
DEFAULT_GENDERS = ["Male", "Female"]
DEFAULT_RACES = [
    "White", "Black", "Latino_Hispanic", "East Asian",
    "Southeast Asian", "Indian", "Middle Eastern"
]


# Globalna lista tymczasowych folderów do czyszczenia przy wyjściu
_temp_dirs_to_cleanup = []


def _cleanup_temp_dirs():
    """Usuwa wszystkie tymczasowe foldery przy zamknięciu programu."""
    for temp_dir in _temp_dirs_to_cleanup:
        if os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                print(f"Usunięto tymczasowy folder: {temp_dir}")
            except Exception as e:
                print(f"Błąd przy usuwaniu {temp_dir}: {e}")


# Zarejestruj funkcję czyszczenia przy wyjściu
atexit.register(_cleanup_temp_dirs)


def _extract_zip_if_needed(root_dir):
    """
    Jeśli root_dir wskazuje na plik .zip, rozpakuje go do tymczasowego folderu.
    W przeciwnym razie zwraca root_dir bez zmian.
    
    Zwraca: ścieżka do folderu zawierającego dane (rozpakowany zip lub oryginalny folder).
    """
    if not isinstance(root_dir, str):
        return root_dir
    
    # Sprawdź czy to plik zip
    if root_dir.lower().endswith('.zip') and os.path.isfile(root_dir):
        print(f"Wykryto archiwum ZIP: {root_dir}")
        print("Rozpakowanie archiwum...")
        
        # Stwórz tymczasowy folder
        temp_dir = tempfile.mkdtemp(prefix="fairface_")
        _temp_dirs_to_cleanup.append(temp_dir)
        
        # Rozpakuj archiwum
        with zipfile.ZipFile(root_dir, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)
        
        print(f"Rozpakowano do: {temp_dir}")
        
        # Jeśli w archiwum jest jeden folder, użyj jego jako root_dir
        items = os.listdir(temp_dir)
        if len(items) == 1 and os.path.isdir(os.path.join(temp_dir, items[0])):
            extracted_dir = os.path.join(temp_dir, items[0])
            print(f"Użyto rozpakowanego folderu: {extracted_dir}")
            return extracted_dir
        else:
            print(f"Użyto rozpakowanego archiwum: {temp_dir}")
            return temp_dir
    
    return root_dir


class LabelEncoder:
    """Zamienia wartości tekstowe etykiet (age/gender/race) na indeksy int i z powrotem."""

    def __init__(self, categories):
        self.categories = list(categories)
        self.to_idx = {c: i for i, c in enumerate(self.categories)}
        self.to_cat = {i: c for i, c in enumerate(self.categories)}

    def encode(self, value):
        """Mapuje etykietę na indeks, dodając nową kategorię, jeśli nie była wcześniej znana."""
        if value not in self.to_idx:
            # Dopisz nieznaną kategorię na końcu (bezpieczny fallback).
            self.categories.append(value)
            idx = len(self.categories) - 1
            self.to_idx[value] = idx
            self.to_cat[idx] = value
        return self.to_idx[value]

    def decode(self, idx):
        return self.to_cat[idx]

    def __len__(self):
        return len(self.categories)


class FairFaceDataset(Dataset):
    """
    Dataset PyTorch zwracający: (obraz_tensor, gender_idx, age_idx, race_idx)

    root_dir     - ścieżka do folderu "FairFace" lub do pliku .zip zawierającego FairFace/
                   (jeśli to plik .zip, zostanie automatycznie rozpakowany)
    csv_name     - "train_labels.csv" albo "val_labels.csv"
    image_size   - docelowy rozmiar obrazu (kwadrat), np. 64 lub 128
    """

    def __init__(self, root_dir, csv_name="train_labels.csv", image_size=64,
                 gender_encoder=None, age_encoder=None, race_encoder=None):
        # Rozpakuj archiwum ZIP jeśli to konieczne
        root_dir = _extract_zip_if_needed(root_dir)
        
        self.root_dir = root_dir
        self.df = pd.read_csv(os.path.join(root_dir, csv_name))

        # Normalizacja nazw kolumn (czasem bywają z dużej/małej litery).
        self.df.columns = [c.strip().lower() for c in self.df.columns]
        assert {"file", "age", "gender", "race"}.issubset(self.df.columns), \
            f"Nieoczekiwane kolumny w {csv_name}: {self.df.columns.tolist()}"

        # Współdzielone encodery, żeby train/val używały tych samych indeksów.
        self.gender_encoder = gender_encoder or LabelEncoder(DEFAULT_GENDERS)
        self.age_encoder = age_encoder or LabelEncoder(DEFAULT_AGE_BUCKETS)
        self.race_encoder = race_encoder or LabelEncoder(DEFAULT_RACES)

        # Transformacja obrazu: resize -> tensor -> normalizacja do [-1, 1].
        self.transform = T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor(),
            T.Normalize([0.5] * 3, [0.5] * 3),  # Skalowanie do [-1, 1] (pod Tanh w generatorze).
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Ścieżka jest budowana względem katalogu z danymi, więc dataset działa zarówno na Linuxie, jak i Windowsie.
        img_path = os.path.join(self.root_dir, str(row["file"]))
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"Nie znaleziono obrazu: {img_path}")

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        gender_idx = self.gender_encoder.encode(str(row["gender"]).strip())
        age_idx = self.age_encoder.encode(str(row["age"]).strip())
        race_idx = self.race_encoder.encode(str(row["race"]).strip())

        return image, gender_idx, age_idx, race_idx

    @property
    def n_genders(self):
        return len(self.gender_encoder)

    @property
    def n_ages(self):
        return len(self.age_encoder)

    @property
    def n_races(self):
        return len(self.race_encoder)
