# Atelier de diffusion MNIST

Atelier sur les modèles de diffusion. Choisissez un chiffre du jeu de test
MNIST, puis déplacez le curseur pour visualiser le bruitage calculé par FastAPI.
La vue **Débruitage** applique le processus inverse du DDPM une fois les poids
du U-Net entraînés.

## Démarrage sous Windows

Prérequis — Python 3.12 et Node.js 22.12 ou ultérieur.

Ouvrez un terminal à la racine du projet pour lancer l’API.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

Depuis un second terminal à la racine du projet, lancez l’interface.

```powershell
Set-Location frontend
npm ci
npm run dev
```

Ouvrez [l’atelier](http://127.0.0.1:5176/) ou la [documentation de l’API](http://127.0.0.1:8765/docs).
Au premier lancement, l’API télécharge le jeu de test dans `.cache/mnist/`.
Les lancements suivants réutilisent les fichiers locaux.

## Entraînement et débruitage

Installez PyTorch dans l’environnement du projet, puis lancez l’entraînement.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe -m backend.train --updates 800 --batch-size 32
```

Le U-Net prédit le bruit gaussien à une étape tirée au hasard. La perte MSE
compare ce bruit prédit avec le bruit effectivement ajouté. Le script entraîne
sur le jeu d’entraînement MNIST et évalue sur 256 images tirées du jeu de test.
Il affiche aussi la MSE obtenue en prédisant toujours zéro.

Le script enregistre les poids sous `.cache/models/ddpm-mnist.pt`. Démarrez
l’API dans le même environnement Python. Dans **Débruitage**, choisissez un
chiffre et une étape de départ, puis lancez le processus inverse. La vue montre
l’image bruitée et plusieurs étapes de la reconstruction.

L’option **Dessiner** permet de tracer un chiffre, mis à l’échelle et centré
dans une image 28 × 28 avant le bruitage et le débruitage.

La vue **Génération** part d’un bruit gaussien pur à l’étape 1000 et applique
le même processus inverse avec les mêmes poids. Elle affiche les étapes
intermédiaires, l’image finale, la graine et le temps de calcul. Une même
graine reproduit la trajectoire sur le même environnement. Le bruit initial
est prévisualisé dès que la graine change. Le bouton **Générer une image**
lance le processus inverse.

## Comparaison DDPM et GAN

Après avoir entraîné le DDPM, entraînez le GAN convolutionnel et mesurez les deux
modèles sur la même machine.

```powershell
.\.venv\Scripts\python.exe -m backend.train_gan --updates 1800 --batch-size 64
.\.venv\Scripts\python.exe -m backend.compare --samples 64 --batch-size 16 --seed 42 --threads 4
```

La commande entraîne un classifieur MNIST indépendant si ses poids sont absents.
Chaque modèle génère le même nombre d’images sur CPU, avec la même taille de lot
et la même graine. Le chronométrage après échauffement exclut le chargement des
poids, l’encodage PNG et la classification. Les graphiques comptent les chiffres
prédits avec au moins 90 % de confiance. La confiance moyenne est un indicateur
de lisibilité à interpréter avec les échantillons affichés.

La commande sauvegarde ses résultats dans `.cache/comparison.json`.
La page **DDPM et GAN** permet de générer une image par modèle. Le DDPM part
d’un bruit gaussien et le GAN utilise un vecteur latent produit avec la même
graine. Le DDPM peut aussi reconstruire une image MNIST bruitée. Le GAN reste
alimenté par son propre vecteur latent.

## Structure du projet

- `backend/mnist.py` lit les fichiers IDX et sélectionne le premier échantillon de chaque chiffre.
- `backend/diffusion.py` calcule le bruitage direct à partir d’un calendrier DDPM linéaire.
- `backend/unet.py` prédit le bruit en fonction de l’image et de l’étape.
- `backend/train.py` entraîne et évalue le U-Net. `backend/reverse.py` exécute le processus inverse.
- `backend/main.py` expose les routes FastAPI et encode les aperçus au format PNG.
- `frontend/` contient l’interface React et Vite au thème Sami Codex. KaTeX affiche l’équation.

L’étape 0 affiche l’image d’origine. Aux étapes 1 à 1000, le bruitage suit
la distribution `q(x_t | x_0)` du DDPM. Pour une graine donnée, le curseur
réutilise le même bruit gaussien à chaque étape afin de faciliter la comparaison.
Les valeurs sont bornées lors de la conversion en PNG. La vue **Bruitage**
fonctionne sans les poids du modèle.

## Rapport académique

Le [rapport PDF](docs/report/rapport.pdf), ses [sources LaTeX et ressources](docs/report/) et les [crédits des illustrations](docs/report/ASSETS.md) sont conservés dans `docs/report/`. Les résultats archivés et leurs limites de traçabilité y restent explicitement distingués des captures ponctuelles.
