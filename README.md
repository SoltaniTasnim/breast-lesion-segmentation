# RoseVision AI — application finale

Application Streamlit de classification et de segmentation d'échographies mammaires.
Ce dépôt contient le front final, le moteur d'inférence et uniquement les cinq
checkpoints utilisés par le système figé. Les expériences précédentes restent
dans l'historique Git et dans le dossier de travail local.

## Lancer sous Windows

1. Installer Python 3.11 ou 3.12.
2. Cloner ce dépôt, puis ouvrir le dossier `application`.
3. Double-cliquer sur `Installer_logiciel.cmd` pour installer les dépendances.
4. Double-cliquer sur `Lancer_logiciel.cmd`.
5. Ouvrir `http://127.0.0.1:8501` si le navigateur ne s'ouvre pas automatiquement.

L'installation nécessite Internet. Les poids sont inclus dans le dépôt ;
l'analyse des images se fait ensuite localement. L'installation CPU est prévue
par défaut. Depuis un terminal, après installation :

```powershell
cd application
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Versions conservées

| Fonction | Modèle | Fichier |
| --- | --- | --- |
| Présence et malignité | Classifier V1 — ResNet18 | `best_classifier.pt` |
| Présence | Classifier V3 — époque 1, ResNet18 | `classifier_epoch_01.pt` |
| Malignité | Classifier V4 — EfficientNet-B3 | `classifier_v4_results/best_classifier_v4.pt` |
| Segmentation | V8 — U-Net, encodeur ResNet18 | `last_unet_v8.pt` |
| Segmentation | V9 corrigée — U-Net++, encodeur EfficientNet-B3 | `v9_corrected_results/best_eligible_unet_v9.pt` |

Les cinq fichiers totalisent environ 216 Mio. Chaque fichier est inférieur à
50 Mio ; Git LFS n'est pas nécessaire pour cette livraison.

La configuration de référence et les empreintes SHA-256 sont dans
`frozen_evaluation/frozen_config.json`. Le moteur vérifie ces empreintes avant
d'autoriser l'analyse. Il ne réentraîne aucun modèle et ne télécharge aucun poids.

La présence combine 25 % de V1 et 75 % de V3 ; la malignité combine 25 % de V1
et 75 % de V4. La segmentation combine 25 % de V8 et 75 % de V9 corrigée.
Les seuils figés sont respectivement 0,265, 0,30 et 0,50. Les règles de fusion
utilisent les sorties originales indépendamment. Les scores ne sont pas des
probabilités cliniques calibrées.

## Organisation

- `application/` : interface actuelle, inférence autonome, dépendances et lanceurs.
- `frozen_evaluation/frozen_config.json` : recette finale et empreintes des poids.
- `frozen_test_results/` : tableaux enregistrés de l'évaluation finale.
- `application/filtered_evaluation_results/` : résultats externes sur 679 images.
- `v4_integration_validation/` : décisions de validation du système final.
- `v7_preparation/` : manifeste et statistiques de préparation des données.
- Dossiers des modèles retenus : uniquement les poids et métadonnées sélectionnés.
- `RELEASE_FILES.txt` : liste explicite des fichiers de cette livraison.

Les datasets BUS-BRA, BUSI et BUS-UCLM, les exemples d'images, les environnements
Python, caches, ZIP, présentations et essais non retenus ne sont pas publiés.
Leurs fichiers locaux sont conservés. La liste blanche de `.gitignore` évite de
les ajouter accidentellement.

## Utilisation et résultats

L'import d'une nouvelle image permet de calculer sa classe, son masque et ses
exports sans installer les datasets d'entraînement. Les pages de performances
utilisent les tableaux enregistrés. Les galeries et exemples nécessitent les
images originales à leurs chemins attendus ; leur absence n'empêche pas
l'analyse d'une image importée. Les courbes historiques ne sont disponibles
que lorsque leur fichier de résultats est présent.

Sur le test interne historique : Dice moyen de segmentation **88,0 %** sur
372 images avec lésion, exactitude à trois classes **83,9 %** sur 391 images et
ROC-AUC de malignité **0,946** sur les lésions connues. Cet ensemble avait déjà
été consulté pendant le développement ; il ne constitue pas un test aveugle
resté intact. Ces chiffres décrivent un ensemble, pas une image importée.

Le test externe filtré comporte **679 images**, après exclusion documentée de
quatre couples image–masque dont l'alignement n'était pas vérifié. Il donne un
Dice moyen de **74,4 %** sur 260 lésions et une exactitude à trois classes de
**59,5 %**. Il est distinct du catalogue externe original de 683 images.

L'exactitude des pixels pour une image importée nécessite son masque réel de
référence, correctement aligné. Sans annotation, l'application ne peut pas
mesurer si sa prédiction est correcte.

Prototype académique : aucune validation clinique n'est revendiquée.
