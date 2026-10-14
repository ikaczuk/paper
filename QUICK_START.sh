#!/bin/bash
# 🚀 SZYBKI START - FairFace cGAN

# Kolor do komunikatów
GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}FairFace cGAN - Szybki Start${NC}"
echo -e "${BLUE}============================================${NC}\n"

# Sprawdzenie czy jesteśmy w dobrym folderze
if [ ! -f "train.py" ]; then
    echo "❌ Plik train.py nie znaleziony. Uruchom z folderu /workspaces/paper"
    exit 1
fi

if [ ! -f "dataset.zip" ]; then
    echo "❌ Plik dataset.zip nie znaleziony."
    exit \1
fi

echo -e "${GREEN}✓ Projekt znaleziony${NC}\n"

# Sprawdzenie Python
echo -e "${BLUE}Sprawdzanie wymagań...${NC}"
python -m py_compile dataset.py models.py train.py generate_interactive.py 2>/dev/null
if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Wszystkie pliki Python są OK${NC}"
else
    echo "❌ Błąd w plikach Python"
    exit 1
fi

echo ""
echo -e "${BLUE}Dostępne polecenia:${NC}\n"

echo -e "${GREEN}1. Trening (z archiwum ZIP - automatycznie rozpakuje się)${NC}"
echo "   python train.py --data_root ./dataset.zip --image_size 64 --epochs 30 --batch_size 128"
echo ""

echo -e "${GREEN}2. Trening testowy (5 epok, mniejszy batch)${NC}"
echo "   python train.py --data_root ./dataset.zip --image_size 64 --epochs 5 --batch_size 64"
echo ""

echo -e "${GREEN}3. Interaktywny generator (po treningu)${NC}"
echo "   python generate_interactive.py --checkpoint ./checkpoints/latest.pt"
echo ""

echo -e "${GREEN}4. Wznowienie treningu${NC}"
echo "   python train.py --data_root ./dataset.zip --epochs 60 --batch_size 128 --resume ./checkpoints/latest.pt"
echo ""

echo -e "${GREEN}5. Wznowienie od konkretnej epoki${NC}"
echo "   python train.py --data_root ./dataset.zip --image_size 64 --epochs 30 --batch_size 128 --resume ./checkpoints/epoch_004.pt"
echo "   # epoch_004.pt = stan po 4. epoce, więc trening zacznie od epoki 5"
echo ""

echo -e "${GREEN}6. Rozpakuj dataset.zip do folderu${NC}"
echo "   unzip dataset.zip"
echo ""

echo -e "${GREEN}7. Zainstaluj wymagane biblioteki${NC}"
echo "   pip install --break-system-packages -r requirements.txt"
echo ""

echo -e "${BLUE}============================================${NC}"
echo -e "${BLUE}Status: ✅ Projekt gotowy do użycia!${NC}"
echo -e "${BLUE}============================================${NC}\n"

echo "Rekomendacja: zacznij od treningu testowego (5 epok)"
echo ""
