from pathlib import Path  # Permet de manipuler les chemins de fichiers.
import csv  # Permet de lire un CSV sans installer de bibliothèque supplémentaire.

project = Path(__file__).resolve().parent  # Récupère le dossier qui contient ce script.
dataset = project / "BUSBRA" / "BUSBRA"  # Pointe vers ton dossier BUS-BRA extrait.
csv_files = sorted(dataset.rglob("*.csv"))  # Cherche les fichiers CSV dans ce dossier et ses sous-dossiers.

if not csv_files:  # Vérifie qu’au moins un CSV a été trouvé.
    raise SystemExit(f"Aucun fichier CSV trouvé dans {dataset}")  # Affiche le chemin à vérifier et arrête le script.

for csv_path in csv_files:  # Parcourt les CSV trouvés, un à la fois.
    print(f"\nFichier : {csv_path.name}")  # Affiche le nom du CSV.
    with csv_path.open(encoding="utf-8-sig", newline="") as file:  # Ouvre le fichier en lecture.
        reader = csv.DictReader(file)  # Utilise la première ligne comme noms de colonnes.
        print("Colonnes :", reader.fieldnames)  # Affiche les noms exacts des colonnes.
        print("Première ligne :", next(reader, None))  # Affiche un exemple de données pour comprendre les colonnes.