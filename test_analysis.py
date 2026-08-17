#!/usr/bin/env python3
"""
test_analysis.py
-----------------
Kompletna analiza projektu bez wymagania torch.
"""

import os
import sys
import json
import tempfile
import shutil
import zipfile
from pathlib import Path

# Barwna konsolola
class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'

def print_ok(msg):
    print(f"{Colors.GREEN}✓ {msg}{Colors.RESET}")

def print_error(msg):
    print(f"{Colors.RED}✗ {msg}{Colors.RESET}")

def print_warn(msg):
    print(f"{Colors.YELLOW}⚠ {msg}{Colors.RESET}")

def print_info(msg):
    print(f"{Colors.BLUE}ℹ {msg}{Colors.RESET}")

def check_file_exists(path, is_required=True):
    """Sprawdza czy plik istnieje."""
    if os.path.isfile(path):
        print_ok(f"Plik istnieje: {path}")
        return True
    else:
        if is_required:
            print_error(f"Brakuje pliku: {path}")
        else:
            print_warn(f"Opcjonalny plik nie znaleziony: {path}")
        return False

def check_zip_structure(zip_path):
    """Sprawdza strukturę archiwum ZIP."""
    print_info(f"\nSprawdzanie archiwum ZIP: {zip_path}")
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            all_files = zf.namelist()
            print_ok(f"Archiwum zawiera {len(all_files)} plików/folderów")
            
            # Szukaj wymaganych plików
            required = [
                'FairFace/train_labels.csv',
                'FairFace/val_labels.csv'
            ]
            
            required_found = {req: any(req in f for f in all_files) for req in required}
            
            for req, found in required_found.items():
                if found:
                    print_ok(f"Znaleziono: {req}")
                else:
                    print_error(f"Brakuje: {req}")
            
            # Sprawdzenie folderów
            folders = set()
            for file in all_files:
                if '/' in file:
                    folder = file.split('/')[0]
                    folders.add(folder)
            
            print_info(f"Foldery w archiwum: {', '.join(sorted(folders))}")
            
            # Sprawdzenie plików treningowych i walidacyjnych
            train_count = sum(1 for f in all_files if 'FairFace/train/' in f and f.endswith('.jpg'))
            val_count = sum(1 for f in all_files if 'FairFace/val/' in f and f.endswith('.jpg'))
            
            if train_count > 0:
                print_ok(f"Znaleziono {train_count} obrazów treningowych")
            else:
                print_error("Brakuje obrazów treningowych")
                
            if val_count > 0:
                print_ok(f"Znaleziono {val_count} obrazów walidacyjnych")
            else:
                print_error("Brakuje obrazów walidacyjnych")
            
            return all(required_found.values()) and train_count > 0 and val_count > 0
            
    except zipfile.BadZipFile:
        print_error(f"Archiwum {zip_path} jest uszkodzone")
        return False
    except Exception as e:
        print_error(f"Błąd przy sprawdzaniu archiwum: {e}")
        return False

def check_csv_structure(zip_path, csv_name):
    """Sprawdza strukturę CSV w archiwum."""
    print_info(f"\nSprawdzanie struktury {csv_name}...")
    
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            csv_path = f'FairFace/{csv_name}'
            if csv_path not in zf.namelist():
                print_error(f"Brakuje {csv_name}")
                return False
            
            with zf.open(csv_path) as f:
                header = f.readline().decode('utf-8').strip()
                print_ok(f"Header {csv_name}: {header}")
                
                # Sprawdzenie wymaganych kolumn
                required_cols = {'file', 'age', 'gender', 'race'}
                csv_cols = set(header.lower().split(','))
                
                if required_cols.issubset(csv_cols):
                    print_ok(f"Wszystkie wymagane kolumny są obecne")
                    return True
                else:
                    missing = required_cols - csv_cols
                    print_error(f"Brakuje kolumn: {missing}")
                    return False
                    
    except Exception as e:
        print_error(f"Błąd przy sprawdzaniu CSV: {e}")
        return False

def test_zip_extraction():
    """Testuje rozpakowanie archiwum."""
    print_info("\nTesting ZIP extraction...")
    
    zip_path = './dataset.zip'
    if not os.path.isfile(zip_path):
        print_error("dataset.zip nie istnieje w bieżącym folderze")
        return False
    
    try:
        temp_dir = tempfile.mkdtemp(prefix="test_fairface_")
        print_info(f"Tymczasowy folder: {temp_dir}")
        
        # Rozpakuj
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(temp_dir)
        
        print_ok("Archiwum rozpakowane pomyślnie")
        
        # Sprawdzenie struktury
        items = os.listdir(temp_dir)
        print_info(f"Zawartość tymczasowego folderu: {items}")
        
        if len(items) == 1 and os.path.isdir(os.path.join(temp_dir, items[0])):
            extracted_dir = os.path.join(temp_dir, items[0])
            print_ok(f"Znaleziono główny folder: {items[0]}")
            
            # Sprawdzenie plików w rozpakowanym folderze
            fairface_contents = os.listdir(extracted_dir)
            print_info(f"Zawartość FairFace/: {fairface_contents}")
            
            required = {'train', 'val', 'train_labels.csv', 'val_labels.csv'}
            found = set(fairface_contents)
            
            if required.issubset(found):
                print_ok("Wszystkie wymagane pliki/foldery są obecne w rozpakowanym archiwum")
            else:
                missing = required - found
                print_error(f"Brakuje: {missing}")
                
                # Czyść
                shutil.rmtree(temp_dir)
                return False
            
            # Sprawdzenie liczby obrazów
            train_count = len([f for f in os.listdir(os.path.join(extracted_dir, 'train')) if f.endswith('.jpg')])
            val_count = len([f for f in os.listdir(os.path.join(extracted_dir, 'val')) if f.endswith('.jpg')])
            
            print_ok(f"Znaleziono {train_count} obrazów treningowych")
            print_ok(f"Znaleziono {val_count} obrazów walidacyjnych")
            
            # Czyść
            shutil.rmtree(temp_dir)
            return True
        else:
            print_warn("Archiwum nie zawiera głównego folderu lub zawiera wiele folderów")
            shutil.rmtree(temp_dir)
            return False
            
    except Exception as e:
        print_error(f"Błąd przy testowaniu rozpakowania: {e}")
        return False

def check_python_syntax():
    """Sprawdza składnię Python."""
    print_info("\nSprawdzanie składni plików Python...")
    
    files = ['dataset.py', 'models.py', 'train.py', 'generate_interactive.py']
    results = {}
    
    for file in files:
        try:
            with open(file, 'r') as f:
                compile(f.read(), file, 'exec')
            print_ok(f"{file} - składnia OK")
            results[file] = True
        except SyntaxError as e:
            print_error(f"{file} - błąd składni: {e}")
            results[file] = False
        except FileNotFoundError:
            print_error(f"{file} - plik nie znaleziony")
            results[file] = False
    
    return all(results.values())

def check_imports_in_files():
    """Sprawdza wymagane importy w plikach."""
    print_info("\nSprawdzanie wymaganych importów...")
    
    checks = {
        'dataset.py': ['import os', 'import zipfile', 'import pandas', 'from PIL import Image', 'from torch.utils.data import Dataset'],
        'models.py': ['import torch', 'import torch.nn as nn'],
        'train.py': ['from dataset import FairFaceDataset', 'from models import Generator, Discriminator'],
        'generate_interactive.py': ['import gradio', 'from models import Generator']
    }
    
    results = {}
    for file, required_imports in checks.items():
        if not os.path.isfile(file):
            print_error(f"{file} - nie znaleziony")
            results[file] = False
            continue
            
        with open(file, 'r') as f:
            content = f.read()
        
        all_found = True
        for import_str in required_imports:
            if import_str in content:
                print_ok(f"{file}: {import_str}")
            else:
                print_error(f"{file}: brakuje {import_str}")
                all_found = False
        
        results[file] = all_found
    
    return all(results.values())

def main():
    """Główna funkcja analizy."""
    print(f"\n{Colors.BLUE}{'='*60}")
    print("ANALIZA PROJEKTU FairFace cGAN")
    print(f"{'='*60}{Colors.RESET}\n")
    
    os.chdir('/workspaces/paper')
    
    # 1. Sprawdzenie struktury projektu
    print_info("1. Sprawdzanie struktury projektu...")
    required_files = [
        'dataset.py',
        'models.py',
        'train.py',
        'generate_interactive.py',
        'requirements.txt',
        'README.md',
        'dataset.zip',
        'checkpoints/',
        'samples/'
    ]
    
    all_files_ok = True
    for file in required_files:
        if os.path.isdir(file):
            if os.path.isdir(file):
                print_ok(f"Folder istnieje: {file}")
            else:
                print_error(f"Brakuje folderu: {file}")
                all_files_ok = False
        else:
            if not check_file_exists(file):
                all_files_ok = False
    
    # 2. Sprawdzenie składni Python
    print("\n" + "="*60)
    syntax_ok = check_python_syntax()
    
    # 3. Sprawdzenie importów
    print("\n" + "="*60)
    imports_ok = check_imports_in_files()
    
    # 4. Sprawdzenie archiwum ZIP
    print("\n" + "="*60)
    zip_ok = check_zip_structure('./dataset.zip')
    
    # 5. Sprawdzenie CSV
    print("\n" + "="*60)
    csv_train_ok = check_csv_structure('./dataset.zip', 'train_labels.csv')
    csv_val_ok = check_csv_structure('./dataset.zip', 'val_labels.csv')
    
    # 6. Test rozpakowania
    print("\n" + "="*60)
    extract_ok = test_zip_extraction()
    
    # Podsumowanie
    print("\n" + "="*60)
    print(f"{Colors.BLUE}PODSUMOWANIE ANALIZY{Colors.RESET}\n")
    
    checks = {
        "Struktura projektu": all_files_ok,
        "Składnia Python": syntax_ok,
        "Wymagane importy": imports_ok,
        "Archiwum ZIP": zip_ok,
        "CSV train_labels": csv_train_ok,
        "CSV val_labels": csv_val_ok,
        "Test rozpakowania": extract_ok
    }
    
    for check_name, result in checks.items():
        status = f"{Colors.GREEN}✓ OK{Colors.RESET}" if result else f"{Colors.RED}✗ BŁĄD{Colors.RESET}"
        print(f"{check_name}: {status}")
    
    all_ok = all(checks.values())
    print(f"\n{Colors.BLUE}{'='*60}{Colors.RESET}")
    
    if all_ok:
        print_ok("\n🎉 PROJEKT JEST GOTOWY DO UŻYCIA!")
        print_info("\nAby uruchomić trening z archiwum ZIP:")
        print(f"  {Colors.BLUE}python train.py --data_root ./dataset.zip --image_size 64 --epochs 30 --batch_size 128{Colors.RESET}")
        print(f"\nAlbo ze zwykłego folderu (po rozpakowania):")
        print(f"  {Colors.BLUE}python train.py --data_root /ścieżka/do/FairFace --image_size 64 --epochs 30 --batch_size 128{Colors.RESET}")
    else:
        print_error("\n❌ Projekt ma problemy. Sprawdź błędy powyżej.")
    
    return 0 if all_ok else 1

if __name__ == '__main__':
    sys.exit(main())
