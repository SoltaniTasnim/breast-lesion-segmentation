from pathlib import Path  # Work with file and folder paths.
from PIL import Image  # Importe Pillow pour lire les dimensions des fichiers PNG.
import csv  # Permet de lire le fichier des métadonnées.
import random 
from sklearn.model_selection import train_test_split
import numpy as np
import matplotlib.pyplot as plt
from PIL import ImageOps
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn
project = Path(__file__).resolve().parent  # Use the folder containing this script.

images_folder = project / "BUSBRA" / "BUSBRA" / "Images"  # Construit le chemin vers ton dossier Images.
images = sorted(images_folder.glob("bus_*.png"))  # Cherche les fichiers correspondants directement dans Images et les trie.

masks = {}  # Store each mask path using its full filename as the key.

for mask in project.rglob("mask_*.png"):  # Visit every mask PNG in the extracted folders.
    if mask.name in masks:  # Check whether two files have the same mask name.
        raise SystemExit(f"Duplicate mask: {mask.name}")  # Stop so we don't pick the wrong copy.
    masks[mask.name] = mask  # Save the path for this mask name.

pairs = []  # Store the matching ultrasound and mask paths.
missing = []  # Store ultrasound filenames that have no matching mask.

for image in images:  # Check each ultrasound one by one.
    mask_name = image.name.replace("bus_", "mask_", 1)  # Turn bus_0001-r.png into mask_0001-r.png.
    if mask_name in masks:  # Check whether the exact matching mask exists.
        pairs.append((image, masks[mask_name]))  # Save the ultrasound and mask together.
    else:  # Handle an ultrasound whose matching mask is missing.
        missing.append(image.name)  # Save its name so you can check it later.

print("Ultrasounds found:", len(images))  # Show how many ultrasound files were found.
print("Matched pairs:", len(pairs))  # Show how many ultrasounds have a matching mask.
print("Missing masks:", len(missing))  # Show how many ultrasounds have no match.

for image, mask in pairs[:3]:  # Show the first three pairs so you can check the names.
    print(image.name, "→", mask.name)  # Print both filenames side by side.


size_mismatches = 0  # Initialise le compteur de paires aux dimensions différentes.

for image_path, mask_path in pairs:  # Parcourt les 1 875 paires déjà associées par nom.
    with Image.open(image_path) as ultrasound, Image.open(mask_path) as mask:  # Ouvre les deux PNG et les ferme automatiquement ensuite.
        if ultrasound.size != mask.size:  # Compare leurs dimensions sous la forme (largeur, hauteur).
            size_mismatches += 1  # Ajoute une paire au compteur si les dimensions diffèrent.
            print(image_path.name, ultrasound.size, "→", mask_path.name, mask.size)  # Affiche les fichiers et leurs dimensions pour les vérifier.

print("Pairs with different sizes:", size_mismatches)  # Affiche le nombre total de paires aux dimensions différentes.

csv_path = project / "BUSBRA" / "BUSBRA" / "bus_data.csv"  # Construit le chemin vers le CSV.
metadata = {}  # Stocke les lignes du CSV avec leur ID comme clé.

with csv_path.open(encoding="utf-8-sig", newline="") as file:  # Ouvre le CSV en lecture.
    for row in csv.DictReader(file):  # Lit chaque ligne sous forme de dictionnaire.
        metadata[row["ID"]] = row  # Range la ligne sous une clé comme "bus_0001-l".

records = []  # Stocke les paires complétées par le numéro de cas et la classe.
missing_metadata = []  # Stocke les noms des images sans ligne correspondante.

for image_path, mask_path in pairs:  # Parcourt les 1 875 paires déjà vérifiées.
    image_id = image_path.stem  # Retire l’extension .png pour obtenir un ID comme "bus_0001-l".
    row = metadata.get(image_id)  # Cherche la ligne du CSV qui porte cet ID.
    if row is None:  # Vérifie si aucune ligne ne correspond.
        missing_metadata.append(image_path.name)  # Garde le nom du fichier à vérifier.
        continue  # Passe à la paire suivante.
    records.append((image_path, mask_path, row["Case"], row["Pathology"]))  # Garde les deux chemins, le cas et la classe.

print("Paires avec métadonnées :", len(records))  # Compte les paires reliées au CSV.
print("Images sans métadonnées :", len(missing_metadata))  # Compte les images sans correspondance.
print("Exemples sans correspondance :", missing_metadata[:5])  # Affiche jusqu’à cinq fichiers à vérifier.

for image_path, mask_path, case, pathology in records[:3]:  # Prend les trois premiers exemples.
    print(image_path.name, "→", mask_path.name, "| Cas :", case, "| Classe :", pathology)  # Affiche les informations associées.



# Each case appears once, even if it has several images.
case_ids = sorted({case for _, _, case, _ in records})

# First split: about 70% for training and 30% held out.
train_case_ids, remaining_case_ids = train_test_split(
    case_ids, test_size=0.30, random_state=42
)

# Second split: divide the remaining 30% equally.
val_case_ids, test_case_ids = train_test_split(
    remaining_case_ids, test_size=0.50, random_state=42
)

# Assign each ultrasound-mask pair using its case ID.
train_cases = set(train_case_ids)
val_cases = set(val_case_ids)
test_cases = set(test_case_ids)

train_records = [record for record in records if record[2] in train_cases]
val_records = [record for record in records if record[2] in val_cases]
test_records = [record for record in records if record[2] in test_cases]


TARGET_SIZE = (256, 256)

def prepare_pair(image_path, mask_path):
    with Image.open(image_path) as image_file, Image.open(mask_path) as mask_file:
        image = image_file.convert("L")
        mask = mask_file.convert("L")

    if image.size != mask.size:
        raise ValueError(f"Image and mask sizes differ for {image_path.name}")

    # Fit both inside the same square and pad the remaining space.
    image = ImageOps.pad(
        image, TARGET_SIZE, method=Image.Resampling.BILINEAR, color=0
    )
    mask = ImageOps.pad(
        mask, TARGET_SIZE, method=Image.Resampling.NEAREST, color=0
    )

    image = np.asarray(image, dtype=np.float32) / 255.0
    mask = (np.asarray(mask) >= 128).astype(np.float32)

    return image, mask



empty_original_masks = []
masks_empty_after_preparation = []

for image_path, mask_path, case, pathology in records:
    with Image.open(mask_path) as mask_file:
        original_mask = np.asarray(mask_file.convert("L"))

    # Is there at least one non-black pixel in the original mask?
    if not np.any(original_mask > 0):
        empty_original_masks.append(mask_path.name)
        continue

    # Is there at least one lesion pixel after preprocessing?
    _, prepared_mask = prepare_pair(image_path, mask_path)

    if not np.any(prepared_mask == 1):
        masks_empty_after_preparation.append(mask_path.name)

print("Pairs checked:", len(records))
print("Originally empty masks:", len(empty_original_masks))
print("First examples:", empty_original_masks[:5])
print("Masks that became empty:", len(masks_empty_after_preparation))
print("First examples:", masks_empty_after_preparation[:5])


class BreastUltrasoundDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_path, mask_path, _, _ = self.records[index]
        image, mask = prepare_pair(image_path, mask_path)

        # Add one channel for the grayscale image and one for the binary mask.
        image = torch.from_numpy(image).unsqueeze(0)
        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


train_dataset = BreastUltrasoundDataset(train_records)
val_dataset = BreastUltrasoundDataset(val_records)

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

images, masks = next(iter(train_loader))

print("Training batch images:", images.shape)
print("Training batch masks:", masks.shape)
print("Mask values in batch:", torch.unique(masks))


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.ReLU(),
    )


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder1 = conv_block(1, 16)
        self.encoder2 = conv_block(16, 32)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(32, 64)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.decoder2 = conv_block(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.decoder1 = conv_block(32, 16)

        self.output = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, images):
        details1 = self.encoder1(images)
        details2 = self.encoder2(self.pool(details1))
        features = self.bottleneck(self.pool(details2))

        features = self.up2(features)
        features = self.decoder2(torch.cat([features, details2], dim=1))

        features = self.up1(features)
        features = self.decoder1(torch.cat([features, details1], dim=1))

        return self.output(features)

# Select 8 training images

small_records = train_records[:8]

small_dataset = BreastUltrasoundDataset(small_records)

small_loader = DataLoader(
    small_dataset,
    batch_size=8,
    shuffle=False
)

print("Overfit test images:", len(small_dataset))
torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training on:", device)

model = SmallUNet().to(device)

bce_loss = nn.BCEWithLogitsLoss()

def loss_function(logits, masks):

    probabilities = torch.sigmoid(logits)

    pixel_dims = (1, 2, 3)

    intersection = (probabilities * masks).sum(
        dim=pixel_dims
    )

    total = (
        probabilities.sum(dim=pixel_dims)
        + masks.sum(dim=pixel_dims)
    )

    soft_dice = (2 * intersection + 1e-6) / (
        total + 1e-6
    )

    dice_loss = 1 - soft_dice.mean()

    return bce_loss(logits, masks) + dice_loss


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 1000

for epoch in range(1, epochs + 1):

    model.train()

    for images, masks in small_loader:

        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()

        logits = model(images)

        loss = loss_function(logits, masks)

        loss.backward()

        optimizer.step()

    # Evaluate on the same 8 images

    if epoch % 25 == 0 or epoch == 1:

        model.eval()

        with torch.no_grad():

            probabilities = torch.sigmoid(model(images))

            predicted_masks = probabilities >= 0.5

            real_masks = masks == 1

            intersection = (
                predicted_masks & real_masks
            ).sum(dim=(1, 2, 3))

            total = (
                predicted_masks.sum(dim=(1, 2, 3))
                + real_masks.sum(dim=(1, 2, 3))
            )

            dice = (
                (2 * intersection + 1e-6)
                / (total + 1e-6)
            ).mean().item()

            print(
                f"Epoch {epoch}/{epochs} | "
                f"Loss: {loss.item():.4f} | "
                f"Training Dice: {dice:.4f} | "
                f"Predicted pixels: {predicted_masks.sum().item()}"
            )
torch.save(
    model.state_dict(),
    project / "overfit_unet.pt"
)

print("Overfit model saved!")

model.eval()

fig, axes = plt.subplots(8, 3, figsize=(10, 24))

with torch.no_grad():

    for i in range(8):

        image, mask = small_dataset[i]

        model_input = image.unsqueeze(0).to(device)

        probabilities = torch.sigmoid(model(model_input))

        predicted_mask = (
            probabilities >= 0.5
        ).float()

        axes[i, 0].imshow(
            image.squeeze().numpy(),
            cmap="gray"
        )
        axes[i, 0].set_title("Ultrasound")

        axes[i, 1].imshow(
            mask.squeeze().numpy(),
            cmap="gray", vmin=0, vmax=1
        )
        axes[i, 1].set_title("Ground Truth")

        axes[i, 2].imshow(
            predicted_mask.squeeze().cpu().numpy(),
            cmap="gray", vmin=0, vmax=1
        )
        axes[i, 2].set_title("Predicted Mask")

        for ax in axes[i]:
            ax.axis("off")

plt.tight_layout()

plt.savefig(
    project / "overfit_predictions.png",
    dpi=150
)

plt.show()