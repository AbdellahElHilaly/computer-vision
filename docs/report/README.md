# Rapport académique : modèles de diffusion

- [PDF final](rapport.pdf)
- [Source principale LaTeX](rapport.tex)
- [Crédits, licences et transformations des figures](ASSETS.md)
- [Inventaire et empreintes des fichiers](assets-manifest.json)

Rapport de cours en français sur la vision par ordinateur et les modèles de diffusion. Il contient quatre chapitres : histoire, théories et concepts, projet DDPM/MNIST avec comparaison GAN archivée, puis conclusion. Le PDF importé comporte 40 pages physiques, dont 33 pages de corps. La date du 23 décembre 2026 sur la couverture est une date de version, pas une échéance officielle attestée.

## Compiler avec les outils déjà disponibles

Depuis ce dossier, avec MiKTeX et les paquets nécessaires déjà installés :

```powershell
pdflatex --disable-installer -interaction=nonstopmode -halt-on-error rapport.tex
pdflatex --disable-installer -interaction=nonstopmode -halt-on-error rapport.tex
```

Aucun téléchargement de paquet n’est activé. Les huit sources TeX actives, les figures, les deux logos et les ressources nécessaires sont inclus. Les compilations produisent des fichiers auxiliaires locaux ; ils sont ignorés par Git dans ce dossier.

Les adaptations typographiques `illustrations-verifiees/derives/projection-lisible.pdf` et `unet-lisible.pdf` sont fournies avec leurs sources TeX. Pour les régénérer, se placer dans leur sous-dossier et compiler les fichiers `.tex` correspondants avec les mêmes options. Le HTML `architecture.html` et ses icônes locales documentent le schéma explicatif de la figure 5 ; ce n’est pas une capture de l’application.

## Périmètre et limites

Les captures authentiques et les mesures archivées sont distinguées. La MSE du checkpoint, 0,0334292063 (affichée 0,033), porte sur la prédiction du bruit. La confiance du classifieur n’est pas une preuve de supériorité perceptuelle. Aucune expérience nouvelle n’est présentée comme reproduite.

La correspondance historique entre les aperçus et les poids actuels, l’environnement exact des mesures, le rattachement administratif du groupe et l’autorisation des logos restent à confirmer. Ces réserves sont conservées dans le PDF et les crédits. Les fichiers de données, poids, caches, documents privés, sauvegardes et rapports d’audit locaux ne sont pas importés. Les articles sources complets ne sont pas dupliqués ; leurs liens et crédits sont conservés.

Les captures précèdent le nouvel interrupteur de thème clair/sombre du frontend et ne constituent pas un test de cette nouvelle commande.
