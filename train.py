"""
train.py
--------
Trening warunkowego GAN (cGAN) na datasecie FairFace.

Użycie:
    python train.py --data_root /sciezka/do/FairFace --epochs 30 --image_size 64
    
    Lub z archiwum ZIP:
    python train.py --data_root /sciezka/do/FairFace.zip --epochs 30 --image_size 64

Wymagania (pip install --break-system-packages):
    torch torchvision pandas pillow tqdm

W trakcie treningu:
    - checkpointy zapisywane są co epokę do ./checkpoints/
    - przykładowe wygenerowane obrazy (siatka) zapisywane są do ./samples/
    - archiwum ZIP jest automatycznie rozpakowane do folderu tymczasowego
"""

import argparse
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from dataset import FairFaceDataset
from models import Generator, Discriminator, LATENT_DIM, weights_init


def parse_args():
    """Parsuje argumenty CLI dla treningu."""
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", type=str, required=True,
                    help="Folder 'FairFace' lub plik .zip zawierający FairFace/ z train/, val/, train_labels.csv, val_labels.csv")
    p.add_argument("--image_size", type=int, default=64, choices=[64, 128])
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--beta1", type=float, default=0.5)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--out_dir", type=str, default=".")
    p.add_argument("--resume", type=str, default=None, help="Ścieżka do checkpointu do wznowienia treningu")
    return p.parse_args()


def resolve_device(requested_device):
    """Zwraca bezpieczne urządzenie obliczeniowe."""
    if requested_device == "cuda" and not torch.cuda.is_available():
        print("CUDA niedostępne, używam CPU.")
        return "cpu"
    return requested_device


def main():
    """Uruchamia pełen proces treningu GAN-a."""
    args = parse_args()
    device = torch.device(resolve_device("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Urządzenie: {device}")

    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    sample_dir = os.path.join(args.out_dir, "samples")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(sample_dir, exist_ok=True)

    # Dataset jest wczytywany z katalogu FairFace i dostarcza etykiety w formie indeksów.
    train_ds = FairFaceDataset(args.data_root, "train_labels.csv", image_size=args.image_size)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=True,
        pin_memory=(device.type == "cuda"),
    )

    n_genders, n_ages, n_races = train_ds.n_genders, train_ds.n_ages, train_ds.n_races
    print(f"Kategorie -> płeć: {n_genders}, wiek: {n_ages}, rasa: {n_races}")

    # Tworzymy oba moduły modelu i inicjalizujemy je zgodnie z zasadami DCGAN.
    G = Generator(n_genders, n_ages, n_races, image_size=args.image_size).to(device)
    D = Discriminator(n_genders, n_ages, n_races, image_size=args.image_size).to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    criterion = nn.BCELoss()
    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, 0.999))

    start_epoch = 0
    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"Nie znaleziono checkpointa do wznowienia: {args.resume}")

        ckpt = torch.load(args.resume, map_location=device)
        required_keys = ["G", "D", "opt_G", "opt_D", "epoch"]
        missing = [key for key in required_keys if key not in ckpt]
        if missing:
            raise KeyError(f"Checkpoint nie zawiera wymaganych kluczy: {missing}")

        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Wznowiono trening od epoki {start_epoch}")

    # Stały zestaw testowy do wizualnej kontroli postępu treningu (te same z każdym krokiem).
    fixed_z = torch.randn(16, LATENT_DIM, device=device)
    fixed_gender = torch.randint(0, n_genders, (16,), device=device)
    fixed_age = torch.randint(0, n_ages, (16,), device=device)
    fixed_race = torch.randint(0, n_races, (16,), device=device)

    for epoch in range(start_epoch, args.epochs):
        pbar = tqdm(train_loader, desc=f"Epoka {epoch + 1}/{args.epochs}")
        for real_imgs, gender_idx, age_idx, race_idx in pbar:
            real_imgs = real_imgs.to(device)
            gender_idx = gender_idx.to(device)
            age_idx = age_idx.to(device)
            race_idx = race_idx.to(device)
            bs = real_imgs.size(0)

            real_labels = torch.full((bs, 1), 0.9, device=device)  # Label smoothing dla stabilniejszego treningu.
            fake_labels = torch.zeros((bs, 1), device=device)

            # --- Trening dyskryminatora ---
            opt_D.zero_grad()
            out_real = D(real_imgs, gender_idx, age_idx, race_idx)
            loss_d_real = criterion(out_real, real_labels)

            z = torch.randn(bs, LATENT_DIM, device=device)
            fake_imgs = G(z, gender_idx, age_idx, race_idx)
            out_fake = D(fake_imgs.detach(), gender_idx, age_idx, race_idx)
            loss_d_fake = criterion(out_fake, fake_labels)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            opt_D.step()

            # --- Trening generatora ---
            opt_G.zero_grad()
            out_fake_for_g = D(fake_imgs, gender_idx, age_idx, race_idx)
            loss_g = criterion(out_fake_for_g, torch.ones((bs, 1), device=device))
            loss_g.backward()
            opt_G.step()

            pbar.set_postfix(loss_d=f"{loss_d.item():.3f}", loss_g=f"{loss_g.item():.3f}")

        # Zapis przykładowych obrazów po każdej epoce, aby śledzić postęp treningu.
        G.eval()
        with torch.no_grad():
            samples = G(fixed_z, fixed_gender, fixed_age, fixed_race)
            samples = (samples + 1) / 2  # Z [-1, 1] do [0, 1].
            save_image(samples, os.path.join(sample_dir, f"epoch_{epoch + 1:03d}.png"), nrow=4)
        G.train()

        ckpt_data = {
            "epoch": epoch,
            "G": G.state_dict(),
            "D": D.state_dict(),
            "opt_G": opt_G.state_dict(),
            "opt_D": opt_D.state_dict(),
            "n_genders": n_genders,
            "n_ages": n_ages,
            "n_races": n_races,
            "image_size": args.image_size,
            "gender_categories": train_ds.gender_encoder.categories,
            "age_categories": train_ds.age_encoder.categories,
            "race_categories": train_ds.race_encoder.categories,
        }

        # Save latest checkpoint (overwritten each epoch)
        latest_path = os.path.join(ckpt_dir, "latest.pt")
        torch.save(ckpt_data, latest_path)

        # Also save a per-epoch checkpoint for easy resume/inspection
        epoch_path = os.path.join(ckpt_dir, f"epoch_{epoch + 1:03d}.pt")
        torch.save(ckpt_data, epoch_path)

    print("Trening zakończony. Checkpointy w:", ckpt_dir)


if __name__ == "__main__":
    main()
