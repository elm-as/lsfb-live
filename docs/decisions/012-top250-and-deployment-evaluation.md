# 012 : Recette v1.5 sur 250 signes et évaluation de déploiement (v1.6)

**Date :** 2026-12-18  
**Statut :** acceptée  
**Auteur :** Elmas (ElmasCore)  

---

## 1. Contexte

Le modèle v1.5 atteint 81,07 % Top-1 sur les 40 signeurs de test, mais sur un vocabulaire de 30 signes. Les features qui ont produit ce gain (doigts centrés sur le poignet, trajectoires cumulées) n'avaient pas été mesurées sur 250 signes, où le meilleur résultat restait celui de la v1.2 (39,68 % Top-1). Le chiffre mis en avant ne disait donc pas ce que vaut le système sur un vocabulaire utile.

Deux autres questions restaient sans réponse :
- la moyenne cache-t-elle des utilisateurs pour qui le système ne marche pas ?
- la confiance affichée en direct, filtrée par un seuil fixe (0,45), veut-elle dire quelque chose ?

## 2. Décision

1. Réentraîner l'architecture BiStream-MSST, sans changement, sur les 250 signes avec les features v1.5 (25 époques, Focal Loss pondérée, même découpage par signeur).
2. Ajouter `scripts/evaluate_deployment.py` :
   - exactitude par signeur (ordre des séquences reconstruit depuis `instances.csv` et vérifié contre les étiquettes) ;
   - calibration par une température unique ajustée sur la **validation** (log-vraisemblance) ;
   - courbe taux de réponse / exactitude et seuil recommandé, plus petit seuil donnant 90 % d'exactitude sur la **validation**.
3. Écrire température et seuil dans `<modèle>.calibration.json`, lu par `LiveInferenceEngine`. Sans fichier, température 1 : comportement inchangé.

## 3. Résultats (test, 40 signeurs jamais vus)

| | 30 signes (v1.5) | 250 signes (v1.6) |
|---|---|---|
| Top-1 / Top-5 | 80,8 % / 95,6 % | 52,2 % / 80,0 % |
| Signeur médian / pire signeur | 82,4 % / 34,8 % | 54,0 % / 26,1 % |
| Température (validation) | 0,675 | 0,90 |
| ECE brute puis calibrée | 0,177 puis 0,025 | 0,069 puis 0,018 |
| Seuil recommandé, couverture et exactitude sur le test | 0,69 : 77,4 % à 90,9 % | 0,83 : 13,1 % à 91,2 % |

Le Top-1 v1.5 recalculé ici (80,8 %) diffère légèrement des 81,07 % publiés, mesurés avec l'ancien script d'évaluation.

## 4. Conséquences

- Le gain de +12,5 points à 250 signes confirme que les features v1.5 ne sont pas un artefact du petit vocabulaire.
- La première source d'erreur est la personne qui signe : 26 % à 68 % selon le signeur, pire signeur identique dans les deux vocabulaires. La prochaine étape est l'adaptation au signeur.
- Le modèle 30 signes reste celui de la démo par défaut. Le modèle 250 signes est fourni dans `models/top250/` ; il est fiable quand il répond mais se prononce rarement à 90 % d'exactitude visée.
- Une partie des confusions est lexicale (`DIFFERENT` et `AUTRE.DIFFERENT`, `DIRE` et `CA-VEUT-DIRE`) : un regroupement de variantes serait à discuter avec un linguiste avant de toucher aux étiquettes.
