# Correction ultra détaillée — Annale Machine Learning / Deep Learning (12 Jan 2024)

Objectif de ce document : te donner une correction **pédagogique**, avec **toutes les étapes** et une méthode “reproductible” (recette) pour que tu puisses refaire seule.

---

## Notations et rappels (à connaître)

- On a un problème de **classification binaire**.
- Dans la partie ROC/AUC, l’énoncé précise : “**probs are confidences for class B**”.
  - Donc **classe positive = B**.
  - On note souvent : positif = 1, négatif = 0.

### Matrice de confusion (binaire)

Pour une règle de décision (par ex. “prédire B si score ≥ seuil”):

- **TP** (true positives) : vrais B prédits B
- **FP** (false positives) : vrais A prédits B
- **TN** (true negatives) : vrais A prédits A
- **FN** (false negatives) : vrais B prédits A

### ROC

- **TPR** (True Positive Rate) = rappel = sensibilité = \(TP / P\)
- **FPR** (False Positive Rate) = \(FP / N\)
  - \(P\) = nombre de positifs réels (ici #B)
  - \(N\) = nombre de négatifs réels (ici #A)

### Gini (arbres de décision)

Pour un nœud contenant deux classes (+ et △ par exemple) :

- \(p_+\) = proportion de “+” dans le nœud
- \(p_-\) = proportion de “△” dans le nœud
- **Indice de Gini** :
  - \(\mathrm{Gini}=1-(p_+^2+p_-^2)\)
  - équivalent binaire : \(\mathrm{Gini}=2p_+(1-p_+)\)

Pour un split (gauche/droite) :

- \(\mathrm{Gini}_{split}=\frac{n_L}{n}\mathrm{Gini}(L)+\frac{n_R}{n}\mathrm{Gini}(R)\)
- **Réduction de perte** :
  - \(\Delta=\mathrm{Gini}(parent)-\mathrm{Gini}_{split}\)
- Le bon split = celui qui **maximise** \(\Delta\) (ou minimise \(\mathrm{Gini}_{split}\)).

### Causalité (do-operator)

Si un confondeur \(Z\) influence à la fois \(X\) et \(Y\), alors :

- \(E[Y\mid do(X=x)] = \sum_z E[Y\mid X=x,Z=z]P(Z=z)\)

---

## A — Kaggle in-class competition

Cette partie dépend de ton travail sur Kaggle. La correction “type” est :

### A1. Team name (48 pts)

- Écrire le **nom exact** de l’équipe / identifiant Kaggle (souvent ton nom + prénom ou ton ID étudiant).
- La note principale vient typiquement du **leaderboard**.

### A2. Algorithmes utilisés (1 pt)

Écrire 1–3 lignes :

- Modèles : ex. Logistic Regression, Random Forest, XGBoost/LightGBM, SVM, MLP, CNN…
- Prétraitements : standardisation, encodage, imputation, sélection de variables…
- Ensembling : moyenne, stacking, bagging…

### A3. Biggest insight (1 pt)

Exemples d’insights acceptables (1–2 phrases) :

- “La validation (CV stratifiée) est plus importante qu’un modèle très complexe.”
- “Le feature engineering a donné plus de gain que changer de modèle.”
- “Attention aux fuites de données : j’ai corrigé le split/les features.”
- “Le tuning (régularisation, learning rate) a fortement réduit l’overfit.”

---

## B — Évaluation ROC/AUC (10 pts)

Données (score = confiance pour la classe B):

| score | vérité terrain |
|---:|:---:|
|0.1|A|
|0.2|A|
|0.3|A|
|0.4|B|
|0.5|A|
|0.6|B|
|0.7|A|
|0.8|B|
|0.9|B|
|1.0|B|

Donc :

- \(P = \#B = 5\)
- \(N = \#A = 5\)

### B1. Méthode pour tracer la ROC (recette)

**Étape 1 — Trier par score décroissant**

On parcourt du plus grand score au plus petit. L’idée :

- au début : seuil \(t > 1.0\) → personne n’est prédit B
- puis on baisse le seuil : chaque fois qu’on “inclut” un exemple, soit TP augmente (si vrai B), soit FP augmente (si vrai A).

**Étape 2 — Mettre à jour TP/FP et calculer TPR/FPR**

On utilise :

- \(TPR = TP / P\)
- \(FPR = FP / N\)

Table complète :

| seuil (on inclut les scores ≥ seuil) | nouvel exemple | TP | FP | TPR | FPR |
|---:|:---:|---:|---:|---:|---:|
| \(>1.0\) | – |0|0|0.0|0.0|
| 1.0 | B |1|0|0.2|0.0|
| 0.9 | B |2|0|0.4|0.0|
| 0.8 | B |3|0|0.6|0.0|
| 0.7 | A |3|1|0.6|0.2|
| 0.6 | B |4|1|0.8|0.2|
| 0.5 | A |4|2|0.8|0.4|
| 0.4 | B |5|2|1.0|0.4|
| 0.3 | A |5|3|1.0|0.6|
| 0.2 | A |5|4|1.0|0.8|
| 0.1 | A |5|5|1.0|1.0|

**Étape 3 — Points ROC**

Tu traces les points \((FPR,TPR)\) dans l’ordre :

\[
(0,0)\to(0,0.2)\to(0,0.4)\to(0,0.6)\to(0.2,0.6)\to(0.2,0.8)\to(0.4,0.8)\to(0.4,1)\to(0.6,1)\to(0.8,1)\to(1,1).
\]

Remarques pédagogiques :

- Quand on ajoute un **vrai B**, on monte verticalement (TPR augmente, FPR constant).
- Quand on ajoute un **vrai A**, on se déplace horizontalement (FPR augmente, TPR constant).

### B2. Calculer l’AUC

Méthode la plus simple ici : “somme des rectangles” par morceaux (car la courbe est en escaliers).

On ne compte que les portions où **FPR augmente** :

- de FPR 0 à 0.2 : TPR = 0.6 → aire = \(0.2\times 0.6 = 0.12\)
- de 0.2 à 0.4 : TPR = 0.8 → aire = \(0.2\times 0.8 = 0.16\)
- de 0.4 à 0.6 : TPR = 1.0 → aire = \(0.2\times 1 = 0.20\)
- de 0.6 à 0.8 : TPR = 1.0 → aire = \(0.2\times 1 = 0.20\)
- de 0.8 à 1.0 : TPR = 1.0 → aire = \(0.2\times 1 = 0.20\)

Somme :

\[
\mathrm{AUC}=0.12+0.16+0.20+0.20+0.20 = 0.88.
\]

Conclusion :

- **AUC = 0.88**, très bon classement des A vs B.

---

## C — Decision Tree (10 pts)

L’énoncé demande de **lire les seuils sur le plot** (“estimated from the plot”).

### C1. Indice de Gini de la racine (recette)

**Étape 1 — Compter les points par classe**

Sur la figure : il y a des “+” et des triangles “△”.

- Compte \(n_+\) = nb de “+”
- Compte \(n_△\) = nb de “△”
- \(n = n_+ + n_△\)

**Étape 2 — Calculer les proportions**

\[
p_+ = \frac{n_+}{n},\qquad p_△=\frac{n_△}{n}
\]

**Étape 3 — Calcul Gini**

\[
\mathrm{Gini}=1-(p_+^2+p_△^2).
\]

Exemple (si tu comptes environ 16 “+” et 4 “△”) :

- \(p_+=0.8\), \(p_△=0.2\)
- \(\mathrm{Gini}=1-(0.64+0.04)=0.32\)

### C2. Faire les splits (recette)

**Règle** : à chaque étape, tester des splits candidats, calculer la perte Gini pondérée, choisir celui qui baisse le plus.

#### Comment choisir des splits candidats “à partir du plot”

Dans un arbre CART axis-aligned :

- split en \(x_1\) : \(x_1 < s\)
- split en \(x_2\) : \(x_2 < s\)

Comme on n’a pas les coordonnées exactes, on estime \(s\) :

- soit au milieu de zones vides
- soit au milieu entre deux “amas” de points

Sur la figure, on voit très clairement des séparations naturelles autour de :

- \(x_1 \approx 0.4\) (sépare un bloc gauche)
- \(x_1 \approx 0.7\) (sépare un bloc droite)
- \(x_2 \approx 0.45\) (sépare triangles au-dessus vs + en dessous dans la zone centrale)

#### Exemple de splits cohérent avec le dessin

Arbre “naturel” :

1) Si \(x_1 < 0.4\) → classe “+” (zone pure, à gauche)
2) Sinon si \(x_1 \ge 0.7\) → classe “+” (zone droite quasi pure)
3) Sinon (zone centrale \(0.4 \le x_1 < 0.7\)) :
   - si \(x_2 < 0.45\) → “+”
   - sinon → “△”

#### Comment calculer la réduction de Gini à chaque split

Pour un split donné :

1) Compter (à gauche) : \(n_{L,+}\), \(n_{L,△}\) → \(n_L=n_{L,+}+n_{L,△}\)
2) Compter (à droite) : \(n_{R,+}\), \(n_{R,△}\) → \(n_R=n_{R,+}+n_{R,△}\)
3) Calculer :

\[
\mathrm{Gini}(L)=1-\left(\left(\frac{n_{L,+}}{n_L}\right)^2+\left(\frac{n_{L,△}}{n_L}\right)^2\right)
\]
\[
\mathrm{Gini}(R)=1-\left(\left(\frac{n_{R,+}}{n_R}\right)^2+\left(\frac{n_{R,△}}{n_R}\right)^2\right)
\]

4) Perte après split :

\[
\mathrm{Gini}_{split}=\frac{n_L}{n}\mathrm{Gini}(L)+\frac{n_R}{n}\mathrm{Gini}(R)
\]

5) Réduction :

\[
\Delta=\mathrm{Gini}(parent)-\mathrm{Gini}_{split}.
\]

**Stop condition** : arrêter quand tous les nœuds sont purs (Gini = 0) ou qu’aucun split n’améliore la perte.

### C3. Arbre final (forme attendue)

Une réponse attendue (cohérente avec le plot) est :

- Si \(x_1 < 0.4\) : “+”
- Sinon si \(x_1 \ge 0.7\) : “+”
- Sinon :
  - Si \(x_2 < 0.45\) : “+”
  - Sinon : “△”

---

## D — Causal inference (15 pts)

Variables :

- \(Z\) : vulnérabilité physique (0 sain, 1 vulnérable)
- \(X\) : vaccination (0 non, 1 oui)
- \(Y\) : fatalité (0 survie, 1 décès)

Données :

- \(P(Z=1)=0.5\)
- \(P(Y=1\mid Z=0,X=1)=0.01\)
- \(P(Y=1\mid Z=0,X=0)=0.04\)
- \(P(Y=1\mid Z=1,X=1)=0.058\)
- \(P(Y=1\mid Z=1,X=0)=0.07\)

### D1. Diagramme causal

La vulnérabilité influence :

- la probabilité de se vacciner \(Z\to X\)
- la fatalité \(Z\to Y\)

Et la vaccination influence la fatalité \(X\to Y\).

Donc :

- \(Z \to X\)
- \(Z \to Y\)
- \(X \to Y\)

### D2. Effet causal moyen (ACE)

On veut :

\[
ACE = E[Y\mid do(X=1)] - E[Y\mid do(X=0)].
\]

Comme \(Z\) est un confondeur, on utilise l’ajustement par backdoor :

\[
E[Y\mid do(X=x)] = \sum_{z\in\{0,1\}} E[Y\mid X=x,Z=z]\;P(Z=z).
\]

**Calcul**

1) Pour \(X=1\) :

\[
E[Y\mid do(X=1)] = 0.5\cdot 0.01 + 0.5\cdot 0.058 = 0.034
\]

2) Pour \(X=0\) :

\[
E[Y\mid do(X=0)] = 0.5\cdot 0.04 + 0.5\cdot 0.07 = 0.055
\]

3) Différence :

\[
ACE = 0.034 - 0.055 = -0.021
\]

Conclusion :

- \(\boxed{ACE=-0.021}\) = la vaccination réduit la fatalité d’environ **2.1 points de pourcentage**.

**Point important (intuition)**

L’énoncé donne aussi :

- fatalité “observée” vaccinés : 5%
- fatalité “observée” non vaccinés : 4.5%

Ce contraste observé peut être trompeur (Simpson) car :

- les vulnérables (risque de base plus élevé) se vaccinent plus → la moyenne des vaccinés est “tirée vers le haut”.

---

## E — QCM (10 questions)

Réponses + mini-justifications :

1) \(K\) typique : **(d) \(K=5\) et \(K=10\)**  
2) Relation \(n\) bootstrap vs \(K\) : **(a) \(n > K\)** (souvent 100–1000 itérations)  
3) Imbalance : **(c) AUC**  
4) Régression : métrique absurde : **(d) ROC**  
5) Lasso/Ridge : **(a) Lasso donne du sparse** (\(L_1\) → coefficients à zéro)  
6) SVM : **(d)** soft-margin tolère des violations  
7) RF/bagging : **(a)** décorrélation par sous-ensemble aléatoire de features  
8) RF classification : \(m\) typique : **(c) \(\sqrt{p}\)**  
9) Boosting depth-1 : **(c)** pas d’interactions (modèle additif)  
10) Boosting/RF : **(a)** boosting peut overfit si trop d’arbres

---

## Partie 2 — Deep Learning

## Questions GANs (Y/N) + explications

1) **Y** (théorie) : avec assez de capacité et entraînement idéal, un GAN peut approximer des distributions riches.  
2) **N** : applications majeures = image (synthèse, translation, SR), pas principalement le texte.  
3) **Y** : inférence = tirer \(z\sim p(z)\) puis calculer \(x=G(z)\) (souvent déterministe).  
4) **N** : ce n’est pas une MLE/likelihood directe ; c’est un jeu min-max.  
5) **Y** : discriminateur = cross-entropy/log-loss binaire.  
6) **Y** : à l’optimum du discriminateur (séparation parfaite), gradient nul.  
7) **Y** : à l’équilibre \(p_g=p_{data}\Rightarrow D^*(x)=1/2\).  
8) **Y** : \(z\) est souvent gaussien/uniforme.  
9) **Y** : objectif = distribution générée indistinguable des données.  
10) **Y** : entraînement = échantillons vrais \(x\) + latents \(z\).

---

## Exercice — Ensemble methods (détaillé)

On considère MSE :

\[
\ell(f(x,\theta),y)=(f(x,\theta)-y)^2.
\]

Une procédure d’apprentissage \(e=(D,c)\) donne \(\theta(e)\).  
On définit :

\[
\bar f(x)=\mathbb E_e[f(x,\theta(e))].
\]

### 1) Décomposition biais-variance

Partir de :

\[
\mathbb E_e[(f-y)^2]=\mathbb E_e[(f-\bar f+\bar f-y)^2]
\]

Développer :

\[
=(\bar f-y)^2 + \mathbb E_e[(f-\bar f)^2] + 2(\bar f-y)\mathbb E_e[f-\bar f]
\]

Or \(\mathbb E_e[f-\bar f]=0\). Donc :

\[
\boxed{\mathbb E_e[(f-y)^2]=(\bar f-y)^2+\mathbb E_e[(f-\bar f)^2]}
\]

Puis en moyennant sur \((x,y)\sim p\) :

\[
\boxed{\mathcal L_e(f)=\mathbb E_{(x,y)\sim p}\big[\mathrm{bias}^2(f\mid x,y)+\mathrm{var}(f\mid x)\big]}
\]
avec :

- \(\mathrm{bias}(f\mid x,y)=y-\bar f(x)\)
- \(\mathrm{var}(f\mid x)=\mathbb E_e[(f(x,\theta(e))-\bar f(x))^2]\)

### 2) Ensemble \(f_{ens}\)

Définir :

\[
f_{ens}(x)=\frac1M\sum_{m=1}^M f_m(x),\quad f_m(x)=f(x,\theta_m)
\]

#### Résultat clé : variance d’une moyenne

\[
\mathrm{var}\left(\frac1M\sum_m f_m\right)
=\frac1{M^2}\sum_m \mathrm{var}(f_m)+\frac1{M^2}\sum_{m\neq m'}\mathrm{cov}(f_m,f_{m'})
\]

Interprétation :

- si les modèles sont **corrélés**, le terme covariance limite le gain
- si les modèles sont **indépendants** (cov=0), la variance est divisée par \(M\)

#### Propriété pour minimiser l’erreur

On veut :

- faible biais
- faible variance
- et surtout : **faible covariance entre modèles** (diversité)

### 3) Weight averaging \(f_{wa}\)

\[
\theta_{wa}=\frac1M\sum_{m=1}^M\theta_m,\quad f_{wa}(x)=f(x,\theta_{wa})
\]

Idée : si les \(\theta_m\) sont proches (fine-tuning depuis un même pré-entraînement), alors :

- \(f_{ens}(x)\approx f_{wa}(x)\)
- mais \(f_{wa}\) est **un seul modèle** à l’inférence (rapide/mémoire faible)

---

## Conseils pour “refaire toute seule” (méthode d’examen)

- ROC/AUC : fais toujours le tableau trié décroissant + colonnes TP/FP/TPR/FPR.
- Arbres : compte les classes dans chaque nœud → calcule Gini → compare les splits.
- Causal : dessine le DAG → identifie confondeur → formule de backdoor.
- QCM : réponds en 1 phrase avec le mot-clé (lasso=L1=sparse, RF=sqrt(p), boosting overfit…).
- Ensemble : retiens “variance ↓ si modèles peu corrélés”.

