# Deep Learning – Atelier 3 : modèles séquentiels pour le NLP arabe (RNN, BiRNN, GRU, LSTM) et GPT-2

**Université Abdelmalek Essaâdi – FST Tanger – Département Génie Informatique**
**Master :** MBD | **Module :** Deep Learning | **Encadrant :** Pr. Elaachak Lotfi
**Étudiant :** BAZZA Mohamed Amine

---

## 1. Objectif

Construire des architectures de réseaux de neurones séquentiels avec PyTorch pour le traitement automatique de la langue arabe :

- **Partie 1** : constituer un jeu de données de textes arabes (thème : **jeux vidéo**) avec un score de pertinence de 0 à 10, appliquer un pipeline de prétraitement NLP, entraîner et comparer **RNN, BiRNN, GRU et LSTM**.
- **Partie 2** : **affiner (fine-tuning) GPT-2** sur un jeu de données personnalisé et générer un paragraphe à partir d'une phrase donnée.

## 2. Contenu du dépôt

| Fichier | Description |
|---|---|
| `part-1.ipynb` | Partie 1 : collecte, score, prétraitement, 4 modèles, évaluation (métriques, perplexité, BLEU) |
| `part-2-gpt.ipynb` | Partie 2 : fine-tuning de GPT-2 et génération de texte |
| `arabic_gaming_relevance.csv` | Jeu de données produit par la partie 1 (texte, score, thème, source, article) |
| `images/` | Figures utilisées dans ce rapport |
| `README.md` | Rapport (ce fichier) |

**Exécution.** Partie 1 sur Google Colab (GPU) puis partie 2 sur Kaggle (GPU, Internet activé, CSV ajouté comme dataset d'entrée). Bibliothèques : PyTorch, BeautifulSoup, NLTK, Qalsadi, scikit-learn, Hugging Face `transformers`.

---

## 3. Partie 1 – Classification / scoring de textes arabes

### 3.1 Collecte des données (web scraping)

Les textes ont été collectés sur **Wikipédia en arabe** (API de recherche + extraction des paragraphes avec **BeautifulSoup**) à partir de requêtes classées en trois groupes :

| Groupe | Exemples de requêtes | Passages |
|---|---|---|
| `gaming` (thème principal) | jeu vidéo, PlayStation, Xbox, Nintendo, Minecraft, e-sport… | 581 |
| `adjacent` (domaines proches) | intelligence artificielle, réalité virtuelle, cinéma d'animation… | 519 |
| `other` (hors sujet) | football, médecine, économie, physique, cuisine… | 613 |

Chaque article est découpé en **passages de 40 à 150 mots** (un passage = un échantillon). On obtient **1 713 passages issus de 407 articles**. Les textes hors sujet sont nécessaires pour que le score couvre toute l'échelle de 0 à 10.

### 3.2 Score de pertinence (0 à 10)

Le score mesure la pertinence d'un passage par rapport aux **jeux vidéo** :

`score = 0,7 × 10 × min(densité de mots-clés / saturation, 1) + 0,3 × prior du thème`, arrondi au 0,5 le plus proche.

- La **densité de mots-clés** utilise un vocabulaire pondéré (termes forts : *لعبة، لاعب، بلايستيشن، نينتندو…* ; termes faibles : *فيديو، بطولة، حاسوب…*).
- Le **prior** vaut 10 (gaming), 4 (adjacent) ou 0 (other).
- Une vérification manuelle d'échantillons a été faite pour contrôler la cohérence des scores.

| Thème | Score moyen | Écart-type |
|---|---:|---:|
| gaming | 7,34 | 2,47 |
| adjacent | 1,41 | 0,79 |
| other | 0,28 | 0,78 |
| **Tous** | **3,02** (médiane 1,0) | 3,50 |

![EDA](images/eda.png)

La distribution est **bimodale** : de grands pics à 0 et à 1 (textes hors sujet ou proches du thème) et un pic à 10 (textes très centrés sur les jeux vidéo), avec peu d'exemples aux scores intermédiaires (3 à 9). Les passages font en général entre 40 et 150 mots.

### 3.3 Pipeline de prétraitement NLP

1. **Normalisation** : suppression des diacritiques et du tatweel, unification des formes de alef / ya / ta marbuta, suppression des URL et des caractères non arabes.
2. **Tokenisation** par expression régulière.
3. **Suppression des mots vides** (liste arabe NLTK, 624 mots).
4. **Racinisation (stemming)** avec ARLSTem (stemmer léger), comparée à la racine ISRI, et **lemmatisation** avec Qalsadi (exemples dans le notebook).
5. **Discrétisation** du score en 3 classes : *faible* (≤ 3,5), *moyenne* (≤ 6,5), *élevée* (> 6,5).

Les modèles de scoring utilisent les **tokens racinisés sans mots vides** (vocabulaire de 5 643 mots). Les modèles de langage utilisent les **tokens normalisés avec mots vides** (vocabulaire de 9 161 mots), car supprimer les mots vides détruirait la structure des phrases.

**Découpage par article** (aucun article n'apparaît dans deux ensembles, pour éviter les fuites) : train 1 226 / validation 244 / test 243 passages. Classes du test : 167 faibles, 28 moyennes, 48 élevées (jeu déséquilibré).

### 3.4 Modèles et réglage des hyperparamètres

Une même classe PyTorch construit les quatre architectures : *Embedding (100) → couches récurrentes → dropout → couche linéaire*. Le **RNN** est un RNN d'Elman (tanh), le **BiRNN** un RNN bidirectionnel (états des deux sens concaténés), puis **GRU** et **LSTM**. Entraînement : Adam, écrêtage du gradient (1,0), early stopping (patience 3, 15 époques max), lot de 64.

**Recherche par grille** (sélection sur la loss de validation) : taille cachée {64, 128} × couches {1, 2} × learning rate {1e-3, 3e-3}, dropout 0,3 → 8 combinaisons par architecture.

| Modèle | Meilleure configuration | MSE validation |
|---|---|---:|
| RNN | hid 64, 2 couches, lr 3e-3 | 0,0459 |
| BiRNN | hid 64, 2 couches, lr 3e-3 | 0,0436 |
| GRU | hid 64, 2 couches, lr 3e-3 | **0,0190** |
| LSTM | hid 128, 2 couches, lr 3e-3 | 0,0232 |

### 3.5 Tâche A – Prédiction du score (jeu de test)

On évalue (a) la **régression** sur le score de 0 à 10 et (b) la **classification** obtenue en discrétisant le score prédit.

| Modèle | MAE | RMSE | R² | Accuracy | Précision | Rappel (sensibilité) | F1 macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| RNN | 1,702 | 2,407 | 0,498 | 0,770 | 0,559 | 0,547 | 0,550 |
| BiRNN | 1,547 | 1,990 | 0,657 | **0,827** | **0,690** | 0,654 | **0,656** |
| GRU | **1,044** | **1,536** | **0,795** | 0,811 | 0,643 | **0,661** | 0,651 |
| LSTM | 1,306 | 1,876 | 0,695 | 0,790 | 0,613 | 0,641 | 0,625 |

Contrôle du surapprentissage (métriques sur l'ensemble d'entraînement) :

| Modèle | MAE | R² | Accuracy | F1 macro |
|---|---:|---:|---:|---:|
| RNN | 1,003 | 0,830 | 0,891 | 0,699 |
| BiRNN | 1,103 | 0,834 | 0,888 | 0,704 |
| GRU | 0,425 | 0,965 | 0,933 | 0,828 |
| LSTM | 0,769 | 0,891 | 0,899 | 0,730 |

**Courbes d'apprentissage (Loss / Epochs)** :

![Courbes de loss](images/courbes_scoring.png)

**Matrices de confusion (test)** :

![Matrices de confusion](images/matrices_confusion.png)

**Interprétation.**
- Le **GRU** est le meilleur en régression (MAE 1,04, R² 0,80) et a la plus faible loss de validation ; le **BiRNN** obtient la meilleure accuracy (82,7 %) et un F1 macro légèrement supérieur (0,656 contre 0,651), l'écart avec le GRU étant faible.
- Le **RNN simple** est le moins bon sur toutes les métriques (R² 0,50) : ses gradients s'atténuent sur des séquences d'une centaine de mots ; ses courbes sont aussi plus instables.
- Le **LSTM**, plus lourd (128 unités), reste derrière le GRU sur ce petit jeu de données.
- Le **GRU surapprend le plus** (R² 0,965 en train contre 0,795 en test) ; la validation du BiRNN remonte après l'époque 7, signe de surapprentissage, ce que l'early stopping limite.
- L'**accuracy est gonflée** par la classe majoritaire (69 % de textes « faibles » dans le test) ; le **F1 macro** est plus représentatif. La classe « moyenne » (28 exemples) est la plus difficile, car ces scores intermédiaires sont ambigus.

### 3.6 Tâche B – Les quatre architectures comme modèles de langage (perplexité et BLEU)

Pour évaluer les « quatre modèles de langage » avec **BLEU**, chaque architecture lit une fenêtre de **12 mots** et prédit le **mot suivant** (le BiRNN lit la fenêtre dans les deux sens, ce qui est valide car elle est entièrement observée). Le texte est ensuite généré mot à mot (décodage glouton) : **BLEU** compare les 12 mots générés aux 12 mots réels qui suivent le prompt (200 prompts du test, BLEU lissé). Hyperparamètres repris de la meilleure configuration de la tâche A.

| Modèle | Perplexité ↓ | Top-1 | Top-5 | BLEU-1 | BLEU-2 |
|---|---:|---:|---:|---:|---:|
| RNN | **399,5** | **0,249** | **0,367** | 0,073 | 0,014 |
| BiRNN | 450,8 | 0,245 | 0,364 | 0,078 | 0,018 |
| GRU | 470,0 | 0,237 | 0,346 | **0,090** | **0,018** |
| LSTM | 436,7 | 0,247 | 0,356 | 0,071 | 0,013 |

![Courbes LM](images/courbes_lm.png)

Exemple de génération (même prompt pour les 4 modèles, texte normalisé) :

| | Texte généré |
|---|---|
| Référence | مايكروسوفت ويندوز ماك او اس اكس بوكس سيريس اكس … |
| RNN | الحاسوب المحموله في عام من خلال الالعاب في عام من خلال الالعاب |
| BiRNN | الحاسوب المحموله من مليون دولار امريكي في عام من قبل شركه سوني |
| GRU | العاب الفيديو في عام علي العاب الفيديو في عام من شركه العاب |
| LSTM | الحاسوب في عام من خلال القرن التاسع عشر في عام من خلال |

**Interprétation.** Les perplexités sont élevées (400 à 470) : le corpus est petit (environ 80 000 fenêtres d'entraînement pour 9 161 mots de vocabulaire) et les modèles apprennent surtout des collocations fréquentes (*في عام*, *من خلال*, *العاب الفيديو*). Le classement est **différent de la tâche A** : le RNN a la meilleure perplexité et les meilleurs top-k, tandis que le GRU a le meilleur BLEU ; les écarts sont faibles et obtenus sur un seul entraînement, donc peu concluants. Les BLEU (< 0,1) sont très bas car la génération est gloutonne et le corpus réduit : ils servent surtout à **comparer** les architectures, pas à juger la qualité absolue.

### 3.7 Comparaison globale (partie 1)

![Comparaison](images/comparaison.png)

Pour **prédire la pertinence d'un texte**, les modèles à portes (**GRU**, puis LSTM) et le **BiRNN** dépassent nettement le RNN simple ; le **GRU** offre le meilleur compromis (erreur la plus faible, entraînement rapide) mais surapprend davantage. Pour la **modélisation du langage**, aucune architecture ne domine clairement sur ce petit corpus.

---

## 4. Partie 2 – GPT-2 : fine-tuning et génération de texte

### 4.1 Configuration

- **Bibliothèque :** Hugging Face `transformers` (successeur de `pytorch-transformers`, qui n'est plus maintenu).
- **Modèle :** `aubmindlab/aragpt2-base` (GPT-2 pré-entraîné sur l'arabe, 135 M de paramètres) ; le GPT-2 original anglais gère mal l'arabe.
- **Jeu de données personnalisé :** les passages de la partie 1 les plus pertinents (**score ≥ 6**) : **415 passages** (376 train / 39 validation, séparés par article), concaténés puis découpés en **blocs de 128 tokens** (371 train / 40 validation).
- **Entraînement :** objectif de modélisation causale (token suivant), AdamW (lr 5e-5, weight decay 0,01), échauffement 5 % puis décroissance linéaire, écrêtage du gradient 1,0, lot de 8, **3 époques**.
- **Génération :** échantillonnage (`temperature` 0,8, `top_k` 50, `top_p` 0,95, `no_repeat_ngram_size` 3).

### 4.2 Résultats

| Époque | Loss train | Loss validation | Perplexité validation |
|---:|---:|---:|---:|
| Avant fine-tuning | – | 5,662 | 287,9 |
| 1 | 7,269 | 5,028 | 152,7 |
| 2 | 5,554 | 4,778 | 118,8 |
| 3 | 5,189 | **4,719** | **112,0** |

![Loss GPT-2](images/gpt2_loss.png)

La **perplexité de validation passe de 287,9 à 112,0** (−61 %) : le modèle s'est adapté au vocabulaire et au style des textes sur les jeux vidéo. La loss de validation baisse à chaque époque, sans signe de surapprentissage sur ces 3 époques. (La loss d'entraînement de l'époque 1, plus élevée, est une moyenne calculée pendant l'adaptation initiale du modèle, avec le dropout actif.)

### 4.3 Génération d'un paragraphe à partir d'une phrase

**Prompt :** « يقدم الاستوديو المطور في اللعبة الجديدة »

- *Avant* : un texte fluide mais générique, centré sur des descriptions de « photos » et d'« éléments de design ».
- *Après* : un texte dans le registre des jeux vidéo (dates de sortie, Sony, Xbox 360, Japon, 2010…) : « يقدم الاستوديو المطور في اللعبة الجديدة التي صدرت في عام 2011، والذي تم إطلاقه في 20 يونيو من قبل شركة سوني في اليابان… »

**Prompt libre :** « أصدرت الشركة لعبة جديدة » → « …تحتوي على مجموعة من عناصر اللعبة، بحيث تحتوي اللعبة على عناصر مختلفة مثل الألغاز… وشخصيات خيالية وشخصيات غامضة… »

**Interprétation.** Après fine-tuning, le vocabulaire est plus spécifique au domaine (plateformes, studios, personnages, dates), mais le modèle **hallucine** (dates incohérentes : 2010, 2011, 2001) et **répète** parfois des expressions (« الرسومات », « الألعاب المصغرة », « شخصيات »). Cela s'explique par la taille très réduite du corpus (environ 47 000 tokens) et le nombre limité d'époques.

---

## 5. Limites

- **Une seule source** (Wikipédia arabe) pour la collecte ; l'ajout de sites d'actualité ou de critiques de jeux (via `NEWS_LISTING_URLS`) rendrait le corpus plus varié.
- Le **score est heuristique** (mots-clés + thème), pas une annotation humaine, et dépend en partie du vocabulaire : les modèles peuvent apprendre ces mots-clés, ce qui facilite la tâche.
- **Jeu de données petit et déséquilibré** (classe « moyenne » : 28 exemples en test), **un seul entraînement** par configuration, grille de réglage réduite : les petits écarts entre modèles ne sont pas statistiquement concluants.
- Pour GPT-2, la **validation est très petite** (39 passages) et seule la perplexité est mesurée (pas de BLEU ni d'évaluation humaine).

## 6. Conclusion

Sur la prédiction de la pertinence de textes arabes, les architectures à portes (**GRU**, LSTM) et le **BiRNN** surpassent le RNN simple, le **GRU** étant le plus précis en régression (MAE 1,04 / R² 0,80) et le **BiRNN** le meilleur en classification (accuracy 82,7 %, F1 macro 0,656). Comme modèles de langage, les quatre architectures restent limitées par la taille du corpus (perplexité 400 à 470, BLEU < 0,1). Le fine-tuning de **GPT-2 arabe** réduit nettement la perplexité (288 → 112) et oriente la génération vers le domaine des jeux vidéo, au prix d'hallucinations et de répétitions liées à la petite taille des données.

## 7. Synthèse : ce que j'ai appris

- **Collecter et nettoyer des textes arabes** sur le web (BeautifulSoup) et construire un jeu de données étiqueté avec un score.
- Appliquer un **prétraitement spécifique à l'arabe** : normalisation, mots vides, racinisation (stemming) et lemmatisation.
- Comprendre et implémenter **RNN, BiRNN, GRU et LSTM** avec PyTorch, régler leurs hyperparamètres (grille, early stopping) et diagnostiquer le surapprentissage avec les courbes de loss.
- Évaluer des modèles séquentiels avec des **métriques de régression et de classification**, la **perplexité** et le **score BLEU**, et découper les données **par article** pour éviter les fuites.
- **Affiner un Transformer pré-entraîné (GPT-2)** sur un corpus personnalisé, mesurer le gain en perplexité et contrôler la génération (température, top-k, top-p, répétitions).
