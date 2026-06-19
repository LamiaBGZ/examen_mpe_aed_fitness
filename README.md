# Examen Final — AED & MPE (Master Gouvernance Data & IA)

## Contexte métier

Une chaîne internationale de fitness souhaite optimiser son activité en anticipant les variations futures de fréquentation et en identifiant les salles et offres à promouvoir dans un contexte de budget marketing limité.

L'objectif est de répondre à deux questions :

* Quel pays va connaître une hausse ou une baisse de fréquentation dans le futur ?
* Quelles salles ou offres doivent être priorisées dans chaque pays ?

---

## Objectifs du projet

Le projet couvre l'ensemble des étapes demandées dans l'énoncé :

* Compréhension du besoin métier
* Analyse Exploratoire des Données (AED)
* Nettoyage et fiabilisation des données
* Construction d'une GOLD DATA
* Création d'un dictionnaire de données
* Modélisation prédictive (SARIMAX, Random Forest, Gradient Boosting)
* Recommandations métier
* Dashboard décisionnel Streamlit

---

## Structure du projet

```text
Examen_mpe/
│
├── examen__fitness_pipeline_lamia.py
├── app.py
├── README.md
├── requirements.txt
│
├── 01_salles_brut.csv
├── 02_signaux_frequentation.xlsx
├── 03_reviews_reseaux.json
├── 04_facteurs_externes.csv
├── 05_cible_recommandation.csv
├── 06_campaign_history.json
├── img_France_fitness_market.png
├── img_Italy_fitness_market.png
├── img_Japan_fitness_market.png
├── img_Morocco_fitness_market.png
├── img_Portugal_fitness_market.png
├── img_Spain_fitness_market.png
│
├── data/
│   ├── gold_data.csv
│   ├── recommandations.csv
│   └── sarimax_forecast_frequentation.csv
│
├── dictionnaire_donnees.csv
├── campaign_clean.csv
├── reviews_clean.csv
├── images_features.csv
│
└── rapport_final/
    └── rapport_management_projet.pdf
```

---

## Pipeline Python

Le script principal :

```bash
python examen_fitness_pipeline_lamia.py
```

réalise les étapes suivantes :

### Partie A — Compréhension métier

* Identification du besoin métier
* Définition du problème de modélisation
* Identification des décisions automatisables et non automatisables

### Partie B — Analyse Exploratoire (AED)

* Analyse des dimensions
* Analyse des types
* Détection des valeurs manquantes
* Détection des doublons
* Détection des incohérences
* Analyse statistique

### Partie C — Nettoyage

* Harmonisation des pays
* Correction des formats
* Imputation des valeurs manquantes
* Suppression des doublons
* Contrôles qualité

### Partie D — GOLD DATA

Création de plusieurs variables dérivées :

* score_attractivite
* score_valeur_abonnement
* score_satisfaction
* impact_meteo
* score_risque
* score_campagne
* score_global

### Partie E — Dictionnaire de données

Documentation métier de plus de 12 variables :

* définition métier
* type
* unité
* source
* règle qualité
* data owner
* vigilance

### Partie F — Modélisation

#### SARIMAX

Prévision de fréquentation par pays à partir des séries temporelles.

Variables exogènes :

* digital_search_index
* lead_conversion_rate

Évaluation :

* MAE
* RMSE
* MAPE

#### Random Forest & Gradient Boosting

Scoring des salles pour la recommandation métier.

### Partie G — Recommandations

Classement des salles selon :

* attractivité
* satisfaction client
* météo
* risque de baisse
* performance marketing

Contraines appliquées :

* budget marketing limité
* maximum 5 recommandations par pays
* exclusion des salles à fort risque

---

## Dashboard Streamlit

Lancement :

```bash
streamlit run app.py
```

Le dashboard est destiné à un comité de direction :

* CEO
* Marketing
* Opérations
* Data Office

### Vue Exécutive

* KPI globaux
* Répartition des salles
* Fréquentation par pays
* Score global par pays
* Insights automatiques

### Vue Qualité des données

* Complétude
* Doublons
* Typologie des variables
* Gouvernance de la donnée

### Vue Forecast

* Réel vs prédit
* Évolution de fréquentation
* MAE
* RMSE
* MAPE
* Interprétation métier

### Vue Recommandations

* Top salles recommandées
* Analyse du risque
* Analyse de l'attractivité
* Exports CSV / Excel / PDF

---

## Installation

Créer un environnement virtuel :

```bash
python -m venv venv
```

Activation :

### Windows

```bash
venv\Scripts\activate
```

### Linux / Mac

```bash
source venv/bin/activate
```

Installation des dépendances :

```bash
pip install -r requirements.txt
```

---

## Résultats générés

Le pipeline produit notamment :

* gold_data.csv
* recommandations.csv
* sarimax_forecast_frequentation.csv
* dictionnaire_donnees.csv

Ces fichiers sont ensuite utilisés par le dashboard Streamlit.

---

## Limites du modèle

* Les prévisions restent dépendantes de la qualité des données historiques.
* Les facteurs macro-économiques non présents dans les données ne sont pas pris en compte.
* La recommandation finale doit être validée par un expert métier.
* Une approche uniquement basée sur l'IA générative est insuffisante car elle ne garantit ni la qualité des données, ni la cohérence des calculs, ni la prise en compte des contraintes métiers et budgétaires.

---

## Auteur

Lamia BOUGUENDOUZ

Examen Final — Master Gouvernance Data & IA
