"""
models.py
---------
Warunkowy GAN (cGAN, styl DCGAN) do generowania syntetycznych twarzy.

Warunkowanie odbywa się na trzech cechach z FairFace:
    - płeć (gender)
    - wiek (age bucket)
    - rasa (race)

Każda cecha ma własną warstwę Embedding. Osadzenia są łączone (concat)
z wektorem szumu z (Generator) albo z mapami cech obrazu (Discriminator),
co pozwala potem "sterować" wygenerowaną twarzą podając inne etykiety
przy tym samym wektorze szumu z (patrz generate_interactive.py).
"""

import torch
import torch.nn as nn


LATENT_DIM = 100
LABEL_EMBED_DIM = 16  # wymiar osadzenia każdej cechy (gender/age/race)


class ConditionEmbedding(nn.Module):
    """Łączy trzy etykiety w jeden wektor osadzenia."""

    def __init__(self, n_genders, n_ages, n_races, embed_dim=LABEL_EMBED_DIM):
        super().__init__()
        self.gender_emb = nn.Embedding(n_genders, embed_dim)
        self.age_emb = nn.Embedding(n_ages, embed_dim)
        self.race_emb = nn.Embedding(n_races, embed_dim)
        self.out_dim = embed_dim * 3

    def forward(self, gender_idx, age_idx, race_idx):
        g = self.gender_emb(gender_idx)
        a = self.age_emb(age_idx)
        r = self.race_emb(race_idx)
        return torch.cat([g, a, r], dim=1)  # [B, out_dim]


class Generator(nn.Module):
    """
    Wejście:  szum z [B, LATENT_DIM] + warunek (gender, age, race)
    Wyjście:  obraz [B, 3, image_size, image_size], wartości w [-1, 1]
    """

    def __init__(self, n_genders, n_ages, n_races, image_size=64, latent_dim=LATENT_DIM):
        super().__init__()
        assert image_size in (64, 128), "Wspierane rozmiary: 64 lub 128"
        self.image_size = image_size
        self.cond_embed = ConditionEmbedding(n_genders, n_ages, n_races)

        in_dim = latent_dim + self.cond_embed.out_dim
        base = 512

        # 4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64 (opcjonalnie -> 128x128)
        layers = [
            nn.ConvTranspose2d(in_dim, base, 4, 1, 0, bias=False),
            nn.BatchNorm2d(base), nn.ReLU(True),                     # 4x4

            nn.ConvTranspose2d(base, base // 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base // 2), nn.ReLU(True),                # 8x8

            nn.ConvTranspose2d(base // 2, base // 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base // 4), nn.ReLU(True),                # 16x16

            nn.ConvTranspose2d(base // 4, base // 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base // 8), nn.ReLU(True),                # 32x32
        ]

        if image_size == 64:
            layers += [
                nn.ConvTranspose2d(base // 8, 3, 4, 2, 1, bias=False),  # 64x64
                nn.Tanh(),
            ]
        else:  # 128
            layers += [
                nn.ConvTranspose2d(base // 8, base // 16, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base // 16), nn.ReLU(True),               # 64x64
                nn.ConvTranspose2d(base // 16, 3, 4, 2, 1, bias=False),  # 128x128
                nn.Tanh(),
            ]

        self.net = nn.Sequential(*layers)

    def forward(self, z, gender_idx, age_idx, race_idx):
        cond = self.cond_embed(gender_idx, age_idx, race_idx)
        x = torch.cat([z, cond], dim=1)
        x = x.view(x.size(0), -1, 1, 1)
        return self.net(x)


class Discriminator(nn.Module):
    """
    Wejście: obraz [B, 3, H, W] + warunek (gender, age, race)
    Wyjście: prawdopodobieństwo "prawdziwości" obrazu [B, 1]

    Warunek jest rzutowany na mapę [B, cond_channels, H, W] i doklejany
    do obrazu jako dodatkowe kanały (standardowa technika w cGAN).
    """

    def __init__(self, n_genders, n_ages, n_races, image_size=64):
        super().__init__()
        self.image_size = image_size
        self.cond_embed = ConditionEmbedding(n_genders, n_ages, n_races)
        cond_channels = 8
        self.cond_proj = nn.Linear(self.cond_embed.out_dim, cond_channels * image_size * image_size)
        self.cond_channels = cond_channels

        base = 64
        in_channels = 3 + cond_channels

        layers = [
            nn.Conv2d(in_channels, base, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),                     # 32x32

            nn.Conv2d(base, base * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 2), nn.LeakyReLU(0.2, inplace=True),  # 16x16

            nn.Conv2d(base * 2, base * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 4), nn.LeakyReLU(0.2, inplace=True),  # 8x8

            nn.Conv2d(base * 4, base * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(base * 8), nn.LeakyReLU(0.2, inplace=True),  # 4x4
        ]

        if image_size == 128:
            layers += [
                nn.Conv2d(base * 8, base * 8, 4, 2, 1, bias=False),
                nn.BatchNorm2d(base * 8), nn.LeakyReLU(0.2, inplace=True),  # 4x4
            ]

        layers += [
            nn.Conv2d(base * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        ]

        self.net = nn.Sequential(*layers)

    def forward(self, image, gender_idx, age_idx, race_idx):
        cond = self.cond_embed(gender_idx, age_idx, race_idx)
        cond_map = self.cond_proj(cond)
        cond_map = cond_map.view(-1, self.cond_channels, self.image_size, self.image_size)
        x = torch.cat([image, cond_map], dim=1)
        out = self.net(x)
        return out.view(-1, 1)


def weights_init(m):
    """Standardowa inicjalizacja wag DCGAN (poprawia stabilność treningu)."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
