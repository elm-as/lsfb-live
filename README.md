# LSFB Live

**Reconnaissance de la langue des signes de Belgique francophone en direct, sur un ordinateur portable, sans carte graphique.**

Une webcam filme la personne, MediaPipe extrait le squelette du corps et des mains, et un réseau de neurones reconnaît le signe en quelques dixièmes de seconde. Le projet est évalué comme un système destiné à de vraies personnes : sur 40 signeurs que le modèle n'a jamais vus, signeur par signeur, avec une confiance calibrée et la possibilité de s'adapter à son utilisateur.

![Studio des signes](docs/assets/studio.png)

| | 30 signes | 250 signes |
|---|---|---|
| Bon signe en premier choix, signeurs jamais vus | **80,8 %** | **52,2 %** |
| Bon signe parmi les 5 premiers | 95,6 % | 80,0 % |
| Signeur médian / signeur le moins bien reconnu | 82,4 % / 34,8 % | 54,0 % / 26,1 % |
| Après adaptation à l'utilisateur | **83,5 %** au lieu de 79,2 % (2 exemples par signe) | **59,2 %** au lieu de 52,3 % (1 exemple par signe) |
| Exactitude quand le système choisit de répondre (seuil réglé sur la validation) | 90,9 %, sur 77 % des signes | 91,2 %, sur 13 % des signes |

<sub>Hasard : 3,3 % sur 30 signes, 0,4 % sur 250. Tous les réglages (température, seuil, paramètres d'adaptation) sont faits sur les signeurs de validation, jamais sur le test.</sub>

---

## Trois façons de l'utiliser

**Reconnaissance en direct** (`scripts/live.py`). Le squelette s'affiche sur l'image de la webcam, le signe reconnu apparaît avec sa confiance, et les signes stables s'enchaînent en une phrase : `PAPA → AIMER → FAMILLE` devient « Papa aime la famille. »

| `AIMER` | `PAPA` (configuration en « L ») | `OUBLIER` (poing fermé) |
| :---: | :---: | :---: |
| ![AIMER](docs/assets/demo_aimer.png) | ![PAPA](docs/assets/demo_papa.jpg) | ![OUBLIER](docs/assets/demo_oublier.jpg) |

**Studio des signes** (`scripts/studio_v3.py`, dans le navigateur). On tape une phrase en français, elle est ramenée à ses gloses LSFB et un personnage la signe en 3D. Chaque geste est reconstitué à partir d'un vrai signeur du corpus (l'exemple le plus représentatif de chaque signe). Les mains sont articulées phalange par phalange, la trajectoire de chaque main est tracée, et la caméra peut tourner autour du personnage ou suivre les mains. Un onglet « Webcam » fait reproduire vos propres gestes au personnage.

**Entraînement guidé** (`scripts/practice.py`). Écran partagé : le modèle à imiter d'un côté, la webcam de l'autre, et une validation quand le signe est reconnu.

---

## Ce que les chiffres disent

**1. Le vocabulaire change tout.** Le même modèle passe de 80,8 % sur 30 signes à 52,2 % sur 250. Le chiffre de 30 signes correspond à un usage guidé (apprentissage, commandes) ; celui de 250 signes est plus proche d'une conversation.

**2. La personne compte plus que le signe.** Sur 250 signes, l'exactitude va de 26 % à 68 % selon le signeur, et le signeur le moins bien reconnu est le même dans les deux vocabulaires. C'est la première source d'erreur, devant la difficulté propre des signes.

**3. Quelques exemples de l'utilisateur corrigent une partie de cet écart.** L'utilisateur signe une ou deux fois chaque mot, puis seule la dernière couche du réseau est réajustée (30 pas de calcul, une fraction de seconde). Sur 30 signes, avec 2 exemples par signe :

| | Sans adaptation | Adapté |
|---|---|---|
| Exactitude moyenne | 79,2 % | 83,5 % |
| Signeur le moins bien reconnu | 29,4 % | 40,6 % |
| Signeurs qui progressent / qui régressent | | 33 / 4 (sur 38) |

Sur 250 signes, la meilleure méthode est différente : on garde le modèle tel quel et on ajoute à ses scores la ressemblance du geste avec les exemples de l'utilisateur (un « prototype » par signe). Avec un seul exemple par signe, l'exactitude passe de 52,3 % à 59,2 %, et 39 signeurs sur 40 progressent. Le prix est réel : il faut que l'utilisateur signe chaque mot du vocabulaire une fois. Le protocole et les deux méthodes sont dans [`scripts/evaluate_signer_adaptation.py`](scripts/evaluate_signer_adaptation.py) ; les réglages sont choisis sur les signeurs de validation, et le modèle de base est comparé sur exactement les mêmes séquences.

**4. La confiance affichée veut dire quelque chose.** Le modèle à 30 signes se sous-estimait : avec l'ancien seuil fixe, il rejetait des réponses justes. Une température apprise sur la validation ramène l'erreur de calibration de 0,177 à 0,025. Le seuil d'affichage est ensuite choisi pour que 9 signes affichés sur 10 soient justes ; à 250 signes, il faut alors accepter que le système ne se prononce que sur 13 % des gestes.

**5. Une partie des erreurs vient des étiquettes.** Les confusions les plus fréquentes à 250 signes opposent des variantes que l'annotation sépare (`DIFFERENT` et `AUTRE.DIFFERENT`, `DIRE` et `CA-VEUT-DIRE`). Les signes les plus durs (`QUI`, `OU`, `FSIGN`) sont courts ou dépendent du contexte.

---

## Comment ça marche

**Les données.** Le corpus LSFB-ISOL de l'Université de Namur : 120 739 signes isolés produits par une centaine de signeurs natifs et annotés par des linguistes, fournis sous forme de squelettes MediaPipe. Le modèle apprend donc sur exactement le format que produit la webcam. Le découpage officiel est fait par signeur : 39 pour l'entraînement, 20 pour la validation, 40 pour le test.

**La normalisation.** Pour qu'un modèle appris sur des vidéos de studio fonctionne devant une webcam de portable :
- chaque image est centrée sur le milieu des épaules et mise à l'échelle par la largeur des épaules ;
- les doigts sont exprimés dans le repère de leur propre poignet, avec l'orientation de la paume ;
- chaque geste est ramené à 40 images (le 95e percentile des durées est de 41 images à 30 images par seconde).

**Les caractéristiques (416 par image).** Positions du corps, forme locale des deux mains, et des descripteurs inspirés de la phonologie des langues signées : emplacement de la main par rapport au visage et au buste, extension des doigts, distance entre les mains, déplacements cumulés depuis le début du geste.

**Le modèle (BiStream-MSST).** Deux flux séparés traitent le corps et les mains, pour que les grands mouvements des bras n'écrasent pas les détails des doigts. Ils sont fusionnés puis passés dans un Transformer temporel. Perte focale pondérée par l'inverse des fréquences, car le signe le plus fréquent compte 15 fois plus d'exemples que le moins fréquent.

**En direct.** Le moteur évalue trois fenêtres à chaque instant (le geste complet, son cœur sans le maintien final, la fin du geste), applique la calibration et lisse les probabilités dans le temps. Il tourne à environ 28 images par seconde sur processeur.

### Évolution des résultats (test, signeurs jamais vus)

| Version | Changement | Signes | Top-1 | Top-5 |
|---|---|---|---|---|
| v1.0 | ConvTransformer, positions seules | 100 | 51,8 % | 82,1 % |
| v1.1 | MSST-Transformer, positions et vitesses | 100 | 54,5 % | 83,2 % |
| v1.2 | Passage à 250 signes | 250 | 39,7 % | 70,7 % |
| v1.3 | BiStream et descripteurs phonologiques | 250 | 37,8 % | 69,3 % |
| v1.5 | Doigts dans le repère du poignet, déplacements cumulés | 30 | 81,1 % | 95,8 % |
| **v1.6** | **Recette v1.5 réentraînée sur 250 signes** | **250** | **52,2 %** | **80,0 %** |

Le détail de chaque choix est dans [`docs/decisions/`](docs/decisions/), les résultats complets dans [`docs/results/`](docs/results/).

---

## Démarrage

```powershell
git clone https://github.com/elm-as/lsfb-live.git
cd lsfb-live
python -m venv .venv            # Python 3.12, requis par MediaPipe
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

```powershell
python scripts/live.py           # reconnaissance en direct (30 signes)
python scripts/studio_v3.py      # studio dans le navigateur, http://127.0.0.1:8765
python scripts/studio_v3.py --enable-webcam
python scripts/practice.py --sentence "Mon papa aime toujours la famille"

# Modèle à 250 signes
python scripts/live.py --model-path models/top250/bistream_v15_top250.pt --mapping-path models/top250/class_mapping.json
```

Les modèles MediaPipe sont téléchargés au premier lancement. En direct : `C` efface la phrase, `Retour arrière` retire le dernier signe, `Q` quitte.

**Reproduire les évaluations** (le corpus se télécharge avec `scripts/download_lsfb_isol.py`, puis `scripts/preprocess.py`) :

```powershell
python scripts/train.py --model bistream --data-dir data/processed --epochs 25
python scripts/evaluate_deployment.py --model-path models/bistream_best.pt --data-dir data/processed_core --out-dir runs/core30
python scripts/evaluate_signer_adaptation.py --model-path models/bistream_best.pt --data-dir data/processed_core --out-dir runs/core30
pytest
```

---

## Organisation du code

```
src/lsfb_live/
├── dataset/       téléchargement, index et compilation du corpus
├── landmarks/     normalisation et caractéristiques (416 par image)
├── recognition/   modèles, entraînement, moteur en direct, construction des phrases
├── avatar/        squelette 3D, lexique français vers gloses, séquenceur
├── capture/       webcam et extraction MediaPipe
└── display/       affichage OpenCV et studio web
```

Le code suit la charte ElmasCore (domaines séparés, fichiers courts) ; 42 tests automatisés couvrent la normalisation, les caractéristiques, les modèles, le moteur en direct et la calibration.

## Limites

- Signes **isolés** : la reconnaissance de phrases enchaînées naturellement (sans pause entre les signes) n'est pas traitée.
- À 250 signes, le système est fiable quand il répond, mais il répond rarement.
- Le lexique du studio se limite aux 30 signes du modèle de démonstration ; les autres mots de la phrase sont ignorés.
- Les expressions du visage, qui portent une partie de la grammaire en LSFB, ne sont pas utilisées.

## Références

- J. Fink, B. Frénay, L. Meurant, A. Cleve. *LSFB-CONT and LSFB-ISOL: Two New Datasets for Vision-Based Sign Language Recognition*. IJCNN 2021. Corpus LSFB, Université de Namur.
- Google, *MediaPipe Tasks Vision* (Pose et Hand Landmarker).

*Projet de Data Science, 2026.*
