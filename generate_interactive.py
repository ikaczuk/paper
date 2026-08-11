"""
generate_interactive.py
------------------------
Interaktywna aplikacja (Gradio) do generowania syntetycznych twarzy
wytrenowanym generatorem cGAN oraz do modyfikacji ich cech w czasie
rzeczywistym: płci, wieku, rasy, oraz płynnej interpolacji między
dwiema losowymi twarzami (miks cech / "morphing" w przestrzeni ukrytej).

Uruchomienie:
    python generate_interactive.py --checkpoint ./checkpoints/latest.pt

Wymagania (pip install --break-system-packages):
    torch torchvision gradio pillow numpy
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image

try:
    import gradio as gr
except ImportError as exc:  # pragma: no cover - zależność jest sprawdzana w czasie uruchomienia
    raise ImportError(
        "Brak zależności Gradio. Zainstaluj wymagane pakiety: "
        "pip install --break-system-packages torch torchvision gradio pillow numpy"
    ) from exc

from models import Generator, LATENT_DIM


def parse_args():
    """Parsuje argumenty CLI dla skryptu interaktywnego."""
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True, help="Ścieżka do pliku checkpointa .pt")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def resolve_device(requested_device):
    """Zwraca bezpieczne urządzenie obliczeniowe. Jeśli CUDA nie jest dostępne, wraca do CPU."""
    if requested_device == "cuda" and not torch.cuda.is_available():
        print("CUDA niedostępne, używam CPU.")
        return "cpu"
    return requested_device


def load_checkpoint(checkpoint_path, device):
    """Wczytuje checkpoint i sprawdza, czy zawiera wszystkie potrzebne klucze."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Nie znaleziono checkpointa: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    required_keys = ["image_size", "gender_categories", "age_categories", "race_categories", "G"]
    missing = [key for key in required_keys if key not in ckpt]
    if missing:
        raise KeyError(f"Checkpoint nie zawiera wymaganych kluczy: {missing}")
    return ckpt


def main():
    """Buduje i uruchamia aplikację Gradio po wczytaniu modelu z checkpointa."""
    args = parse_args()
    device = torch.device(resolve_device(args.device))

    ckpt = load_checkpoint(args.checkpoint, device)
    image_size = ckpt["image_size"]
    gender_categories = ckpt["gender_categories"]
    age_categories = ckpt["age_categories"]
    race_categories = ckpt["race_categories"]

    # Tworzymy generator zgodny z architekturą używaną podczas treningu.
    G = Generator(
        len(gender_categories),
        len(age_categories),
        len(race_categories),
        image_size=image_size,
    ).to(device)
    G.load_state_dict(ckpt["G"])
    G.eval()

    # Bieżący wektor szumu "bazowej twarzy" jest przechowywany w pamięci między wywołaniami,
    # dzięki czemu zmiana suwaka cechy modyfikuje tę samą twarz zamiast losować nową za każdym razem.
    state = {"z": torch.randn(1, LATENT_DIM, device=device)}

    def _tensor_to_pil(img_tensor):
        """Konwertuje tensor obrazu z zakresu [-1, 1] na obiekt PIL."""
        img = (img_tensor.clamp(-1, 1) + 1) / 2  # [-1, 1] -> [0, 1]
        img = img.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        img = (img * 255).astype(np.uint8)
        return Image.fromarray(img)

    @torch.no_grad()
    def generate(gender_label, age_label, race_label, new_random_seed):
        """Generuje twarz dla wybranych etykiet. Jeśli new_random_seed=True, losuje nowy wektor z."""
        if new_random_seed:
            state["z"] = torch.randn(1, LATENT_DIM, device=device)

        gender_idx = torch.tensor([gender_categories.index(gender_label)], device=device)
        age_idx = torch.tensor([age_categories.index(age_label)], device=device)
        race_idx = torch.tensor([race_categories.index(race_label)], device=device)

        img = G(state["z"], gender_idx, age_idx, race_idx)
        return _tensor_to_pil(img)

    @torch.no_grad()
    def interpolate_faces(gender_label, age_label, race_label, mix_ratio):
        """
        Płynna interpolacja między dwoma losowymi wektorami szumu (z_a, z_b) przy
        stałych etykietach - pozwala zobaczyć ciągłe przejście "tożsamości" twarzy
        (inny rodzaj interaktywnej modyfikacji cech, niezależny od etykiet).
        """
        torch.manual_seed(0)
        z_a = torch.randn(1, LATENT_DIM, device=device)
        torch.manual_seed(1)
        z_b = torch.randn(1, LATENT_DIM, device=device)

        z_mix = (1 - mix_ratio) * z_a + mix_ratio * z_b

        gender_idx = torch.tensor([gender_categories.index(gender_label)], device=device)
        age_idx = torch.tensor([age_categories.index(age_label)], device=device)
        race_idx = torch.tensor([race_categories.index(race_label)], device=device)

        img = G(z_mix, gender_idx, age_idx, race_idx)
        return _tensor_to_pil(img)

    with gr.Blocks(title="FairFace cGAN - generator syntetycznych twarzy") as demo:
        gr.Markdown(
            "## Generowanie syntetycznych twarzy (cGAN wytrenowany na FairFace)\n"
            "Zmieniaj cechy suwakami/listami rozwijanymi, aby modyfikować wygenerowaną twarz "
            "w czasie rzeczywistym. Zaznacz **'Nowa losowa twarz'**, aby wylosować zupełnie nową tożsamość."
        )

        # Pierwsza kolumna zawiera kontrolki wyboru cech demograficznych.
        with gr.Row():
            with gr.Column():
                gender_dd = gr.Dropdown(choices=gender_categories, value=gender_categories[0], label="Płeć")
                age_dd = gr.Dropdown(
                    choices=age_categories,
                    value=age_categories[len(age_categories) // 2],
                    label="Grupa wiekowa",
                )
                race_dd = gr.Dropdown(choices=race_categories, value=race_categories[0], label="Rasa")
                new_seed_chk = gr.Checkbox(label="Nowa losowa twarz (nowe ziarno szumu)", value=False)
                gen_btn = gr.Button("Generuj / Zaktualizuj twarz", variant="primary")
            with gr.Column():
                out_image = gr.Image(label="Wygenerowana twarz", type="pil")

        # Kliknięcie przycisku uruchamia generator dla aktualnie wybranych etykiet.
        gen_btn.click(generate, inputs=[gender_dd, age_dd, race_dd, new_seed_chk], outputs=out_image)

        # Automatyczna aktualizacja przy każdej zmianie cechy pozwala zachować ciągłą interakcję.
        for ctrl in (gender_dd, age_dd, race_dd):
            ctrl.change(generate, inputs=[gender_dd, age_dd, race_dd, gr.State(value=False)], outputs=out_image)

        gr.Markdown("---\n### Interpolacja tożsamości (miks dwóch losowych twarzy przy tych samych cechach)")
        with gr.Row():
            mix_slider = gr.Slider(0.0, 1.0, value=0.0, step=0.01, label="Współczynnik miksu (0 = twarz A, 1 = twarz B)")
            interp_image = gr.Image(label="Interpolowana twarz", type="pil")

        mix_slider.change(interpolate_faces, inputs=[gender_dd, age_dd, race_dd, mix_slider], outputs=interp_image)

    demo.launch()


if __name__ == "__main__":
    main()
