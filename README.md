# Atelier de diffusion MNIST

Première étape du projet sur les modèles de diffusion. Choisissez un chiffre du
jeu de test MNIST, puis déplacez le curseur pour visualiser le bruitage calculé
par FastAPI.

La navigation rassemble les étapes de l’expérience et les livrables. Le bruitage
est disponible. Le débruitage, la génération, la comparaison, le rapport et la
présentation ont chacun leur page en attendant leur intégration.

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

## Structure du projet

- `backend/mnist.py` lit les fichiers IDX et sélectionne le premier échantillon de chaque chiffre.
- `backend/diffusion.py` calcule le bruitage direct à partir d’un calendrier DDPM linéaire.
- `backend/main.py` expose les routes FastAPI et encode les aperçus au format PNG.
- `frontend/` contient l’interface React et Vite au thème Sami Codex. KaTeX affiche l’équation.

L’étape 0 affiche l’image d’origine. Aux étapes 1 à 1000, le bruitage suit
la distribution `q(x_t | x_0)` du DDPM. Pour une graine donnée, le curseur
réutilise le même bruit gaussien à chaque étape afin de faciliter la comparaison.
Les valeurs sont bornées lors de la conversion en PNG. Cette étape fonctionne
sans entraînement.
