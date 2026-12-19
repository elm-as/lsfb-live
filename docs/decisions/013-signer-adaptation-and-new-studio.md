# 013 : Adaptation au signeur et nouveau studio (v1.7)

**Date :** 2026-12-19  
**Statut :** acceptée  
**Auteur :** Elmas (ElmasCore)  

---

## 1. Adaptation au signeur

La décision 012 a montré que l'écart entre personnes est la première source d'erreur (26 % à 68 % selon le signeur à 250 signes). Question : quelques exemples fournis par l'utilisateur suffisent-ils à réduire cet écart ?

**Protocole** (`scripts/evaluate_signer_adaptation.py`) : pour chaque signeur de test, k exemples par signe servent d'inscription et le reste d'évaluation ; le modèle de base est mesuré sur les mêmes séquences restantes. Deux méthodes, sans réentraîner le réseau :
- **prototypes** : logits du modèle + alpha fois la similarité cosinus entre le geste et la moyenne des exemples de l'utilisateur pour chaque signe ;
- **tête réajustée** : 30 pas de descente de gradient sur la seule couche finale, avec rappel L2 vers les poids d'origine.

Alpha et le pas sont choisis sur les 20 signeurs de validation (grilles élargies jusqu'à ce que l'optimum soit intérieur), puis appliqués tels quels au test. Résultats moyens sur 5 tirages des exemples d'inscription.

| | k | Base | Prototypes | Tête réajustée | Signeurs améliorés (meilleure méthode) |
|---|---|---|---|---|---|
| 30 signes | 1 | 79,2 % | 83,1 % | 83,1 % | 30 sur 38 (tête) |
| 30 signes | 2 | 79,2 % | 82,5 % | **83,5 %** | 33 sur 38 (tête) |
| 250 signes | 1 | 52,3 % | **59,2 %** | 55,9 % | 39 sur 40 (prototypes) |
| 250 signes | 2 | 52,5 % | 59,3 % | 56,3 % | 40 sur 40 (prototypes) |

**Conséquences.** L'adaptation aide presque tout le monde, et davantage les signeurs mal reconnus à 30 signes (pire signeur de 29 % à 41 % avec la tête réajustée, k = 2). Un troisième exemple n'apporte rien. À 250 signes, le gain de 7 points suppose que l'utilisateur signe chaque mot une fois : c'est un coût d'inscription réel. L'intégration au moteur en direct (écran d'inscription) reste à faire.

## 2. Nouveau studio

Le studio v3 animait un maillage Mixamo de 67 os par quaternions. Visuellement, le résultat ressemblait à un mannequin de crash-test et restait souvent figé en T quand le recalage échouait. Le nouveau studio construit le personnage directement à partir des positions 3D renvoyées par `/api/pose` : buste, bras coniques, paumes et 15 phalanges par main, sans maillage externe. Il ajoute les trajectoires des mains, une frise de la phrase en cours et une caméra qui peut suivre les mains. `models/human_rig.glb` et `human_rig_driver.js` sont supprimés (récupérables dans l'historique Git).
