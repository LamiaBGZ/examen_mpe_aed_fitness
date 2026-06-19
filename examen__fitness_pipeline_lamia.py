"""
=============================================================================
EXAMEN FINAL — Master Gouvernance IM (AED + MPE)
Chaîne internationale de fitness — Pipeline complet
=============================================================================
Parties couvertes :
  A. Compréhension du besoin métier
  B. Analyse Exploratoire des Données (AED)
  C. Nettoyage et fiabilisation
  D. Construction de la GOLD DATA (7 variables dérivées)
  E. Dictionnaire de données (13 variables documentées)
  F. Modélisation IA + évaluation
       F.1 — SARIMAX : prévision temporelle de la fréquentation par pays
             (vraie série temporelle 2022-2025, AR+I+MA+saisonnalité+exogènes)
       F.2 — RandomForest / GradientBoosting : scoring salle-level (cross-
             sectionnel), utilisé pour la recommandation (Partie G)
  G. Recommandation métier (max 5 par pays, contraintes météo + budget)
=============================================================================
Dépendances additionnelles requises pour F.1 :
    pip install statsmodels
=============================================================================
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
from PIL import Image

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

# =============================================================================
# ⚙️  CONFIGURATION
# =============================================================================

BASE = r"C:\Users\bougu\PyCharmMiscProject\Examen_mpe"

# =============================================================================
# 📁 PARTIE 1 — CHARGEMENT DES DONNÉES (NE PAS MODIFIER)
# =============================================================================

df_salles   = pd.read_csv(os.path.join(BASE, "01_salles_brut.csv"))
df_facteurs = pd.read_csv(os.path.join(BASE, "04_facteurs_externes.csv"), sep=";")
df_cible    = pd.read_csv(os.path.join(BASE, "05_cible_recommandation.csv"), sep=";")
df_signaux  = pd.read_excel(os.path.join(BASE, "02_signaux_frequentation.xlsx"))

with open(os.path.join(BASE, "03_reviews_reseaux.json"), encoding="utf-8") as f:
    df_reviews = pd.json_normalize(json.load(f))

with open(os.path.join(BASE, "06_campaign_history.json"), encoding="utf-8") as f:
    df_campaign = pd.json_normalize(json.load(f))

image_files = [fn for fn in os.listdir(BASE) if fn.endswith(".png")]
image_data  = []
for fn in image_files:
    img = Image.open(os.path.join(BASE, fn))
    arr = np.array(img)
    image_data.append({
        "country"         : fn.split("_")[1],
        "width"           : arr.shape[1],
        "height"          : arr.shape[0],
        "mean_pixel_value": arr.mean(),
        "file_size_bytes" : os.path.getsize(os.path.join(BASE, fn)),
    })
df_images = pd.DataFrame(image_data)

# =============================================================================
# 🧠 PARTIE A — COMPRÉHENSION DU BESOIN MÉTIER
# =============================================================================

print("""
╔══════════════════════════════════════════════════════════════════╗
║  PARTIE A — COMPRÉHENSION DU BESOIN MÉTIER                      ║
╚══════════════════════════════════════════════════════════════════╝

Besoin métier principal :
  La chaîne fitness veut anticiper les variations de fréquentation
  par pays et identifier les offres à promouvoir en priorité,
  dans un contexte de budget marketing limité.

Problème de modélisation :
  → Régression supervisée (prédiction du volume de membres actifs,
    proxy de la fréquentation, à partir de signaux historiques,
    facteurs externes, satisfaction client et performance campagnes).
  → Approche temporelle : les données signaux couvrent 2022-2025,
    ce qui impose un split temporel strict (pas de shuffle).

Décisions que le modèle peut éclairer :
  ✅ Allocation du budget marketing par pays / salle
  ✅ Choix des offres à promouvoir (abonnements, packs…)
  ✅ Optimisation de la fréquentation (salles sous-performantes)

Décisions hors périmètre du modèle (humain nécessaire) :
  ❌ Stratégie globale d'expansion
  ❌ Ouverture / fermeture de salles
  ❌ Politique tarifaire globale

Notes métier critiques :
  ⚠️  Bonne salle ≠ fréquentation élevée.
  ⚠️  La météo est un facteur externe fort (heatwave, rain_period).
  ⚠️  Attractivité ≠ capacité réelle disponible.
  ⚠️  Une IA générative seule est insuffisante : elle ne peut pas
      intégrer les contraintes budgétaires, les règles métier locales,
      ni garantir la cohérence des données sur la durée.
""")

# =============================================================================
# 🔍 PARTIE B — ANALYSE EXPLORATOIRE DES DONNÉES (AED)
# =============================================================================

# Standardisation colonnes pour l'AED
for df in [df_salles, df_signaux, df_reviews, df_facteurs, df_campaign, df_images]:
    df.columns = df.columns.str.lower().str.strip().str.replace(" ", "_")

def eda(df: pd.DataFrame, name: str) -> None:
    sep = "═" * 60
    print(f"\n{sep}")
    print(f"  📊  AED — {name}")
    print(sep)
    print(f"  Dimensions      : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    print(f"  Colonnes        : {list(df.columns)}")
    print(f"\n  Types :\n{df.dtypes.to_string()}")

    na = df.isnull().sum()
    if na.any():
        print(f"\n  ⚠️  Valeurs manquantes :\n{na[na > 0].to_string()}")
    else:
        print("\n  ✅ Aucune valeur manquante")

    dups = df.duplicated().sum()
    print(f"\n  Doublons : {dups}" + (" ⚠️" if dups else " ✅"))

    # Détection incohérences de casse sur colonnes catégorielles
    for col in df.select_dtypes(include="object").columns:
        uniq = df[col].dropna().unique()
        lower_vals = [str(v).lower() for v in uniq]
        if len(lower_vals) != len(set(lower_vals)):
            print(f"\n  ⚠️  Incohérence casse dans '{col}' : {list(uniq)}")

    # Détection valeurs aberrantes simples sur colonnes numériques
    for col in df.select_dtypes(include=[np.number]).columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        outliers = df[(df[col] < q1 - 3*iqr) | (df[col] > q3 + 3*iqr)]
        if len(outliers):
            print(f"\n  ⚠️  Outliers extrêmes dans '{col}' : {len(outliers)} valeur(s)")

    print(f"\n  Statistiques numériques :\n{df.describe().to_string()}")
    print(f"\n  Aperçu :\n{df.head(3).to_string()}")

for df, name in [
    (df_salles,   "01 — Salles brut"),
    (df_signaux,  "02 — Signaux fréquentation"),
    (df_reviews,  "03 — Reviews réseaux sociaux"),
    (df_facteurs, "04 — Facteurs externes"),
    (df_campaign, "06 — Campaign history"),
    (df_images,   "Images — features visuelles"),
]:
    eda(df, name)

# =============================================================================
# 🧼 PARTIE C — NETTOYAGE ET FIABILISATION
# =============================================================================

print("\n" + "═"*60)
print("  🧼  PARTIE C — NETTOYAGE ET FIABILISATION")
print("═"*60)

# ── C1. Harmonisation des noms de pays ───────────────────────────
# Problème : valeurs mixtes ('france', 'SPAIN', 'Italia', 'Maroc')
# Solution : passage en minuscules + map vers valeur canonique + capitalize
COUNTRY_MAP = {
    "france"  : "France",
    "spain"   : "Spain",
    "italia"  : "Italy",
    "maroc"   : "Morocco",
    "germany" : "Germany",
    "usa"     : "USA",
    "japan"   : "Japan",
    "portugal": "Portugal",
}

for df in [df_salles, df_signaux, df_reviews, df_facteurs, df_campaign, df_images]:
    df["country"] = (
        df["country"].str.strip().str.lower()
        .replace(COUNTRY_MAP)
        .str.capitalize()
    )

print("  ✅ Pays harmonisés")

# ── C2. Conversions de types robustes ─────────────────────────────
# monthly_price : string → float (pd.to_numeric capte les valeurs non convertibles)
df_salles["monthly_price"] = pd.to_numeric(df_salles["monthly_price"], errors="coerce")

# campaign_budget : peut contenir 'unknown' → NaN via errors='coerce'
df_campaign["campaign_budget"] = pd.to_numeric(df_campaign["campaign_budget"], errors="coerce")

print("  ✅ Types corrigés (monthly_price float, campaign_budget float)")

# ── C3. Normalisation des variables catégorielles ─────────────────
# weather_condition : 'BAD' et 'bad' coexistent → normaliser en minuscules
df_facteurs["weather_condition"] = df_facteurs["weather_condition"].str.lower().str.strip()
df_facteurs["competition_level"] = df_facteurs["competition_level"].str.lower().str.strip()
df_facteurs["price_pressure"]    = df_facteurs["price_pressure"].str.lower().str.strip()
print("  ✅ Variables catégorielles normalisées (casse)")

# ── C4. Traitement des valeurs manquantes ─────────────────────────
# Justification : taux de NA < 2% partout → imputation par médiane (simple, justifiée)
# On n'utilise pas la moyenne car plus robuste aux outliers

df_salles["capacity"]      = df_salles["capacity"].fillna(df_salles["capacity"].median())
df_salles["rating"]        = df_salles["rating"].fillna(df_salles["rating"].median())
df_salles["monthly_price"] = df_salles["monthly_price"].fillna(df_salles["monthly_price"].median())

df_signaux["attendance_index"] = df_signaux["attendance_index"].fillna(
    df_signaux["attendance_index"].median()
)
df_facteurs["avg_temperature_c"] = df_facteurs["avg_temperature_c"].fillna(
    df_facteurs["avg_temperature_c"].median()
)
df_campaign["conversion_rate"] = df_campaign["conversion_rate"].fillna(
    df_campaign["conversion_rate"].median()
)
df_campaign["campaign_budget"] = df_campaign["campaign_budget"].fillna(
    df_campaign["campaign_budget"].median()
)

print("  ✅ Valeurs manquantes imputées (médiane)")

# ── C5. Suppression des doublons ──────────────────────────────────
for name, df in [("salles", df_salles), ("signaux", df_signaux),
                  ("reviews", df_reviews), ("facteurs", df_facteurs),
                  ("campaign", df_campaign)]:
    before = len(df)
    df.drop_duplicates(inplace=True)
    removed = before - len(df)
    if removed:
        print(f"  ⚠️  {name} : {removed} doublon(s) supprimé(s)")

print("  ✅ Doublons traités")

# ── C6. Flag métier : salle attractive mais sous-exploitée ────────
# Justification énoncé : 'bonne salle ≠ fréquentation élevée'
# On flag pour investigation, on ne supprime pas (l'info est utile)
df_salles["flag_sous_exploitation"] = (
    (df_salles["attractiveness"] >= 7.0) &
    (df_salles["active_members"] < df_salles["active_members"].quantile(0.25))
).astype(int)

n_flag = df_salles["flag_sous_exploitation"].sum()
print(f"\n  ⚠️  {n_flag} salle(s) attractive(s) mais sous-exploitée(s) → flag créé (ne pas supprimer)")

# =============================================================================
# 🧱 PARTIE D — CONSTRUCTION DE LA GOLD DATA
# =============================================================================

print("\n" + "═"*60)
print("  🧱  PARTIE D — GOLD DATA + VARIABLES DÉRIVÉES")
print("═"*60)

# ── Agrégation Reviews par salle ──────────────────────────────────
reviews_agg = df_reviews.groupby(["country", "gym_id"]).agg(
    avg_review_score = ("score", "mean"),
    review_count     = ("review_id", "count"),
    positive_ratio   = ("sentiment", lambda x: (x == "positive").mean()),
    negative_ratio   = ("sentiment", lambda x: (x == "negative").mean()),
).reset_index()

# ── Agrégation Campagnes par salle ───────────────────────────────
campaign_agg = df_campaign.groupby(["country", "gym_id"]).agg(
    avg_roi             = ("roi", "mean"),
    avg_conversion_rate = ("conversion_rate", "mean"),
    campaign_count      = ("campaign_id", "count"),
    success_rate        = ("status", lambda x: (x == "SUCCESS").mean()),
    total_budget        = ("campaign_budget", "sum"),
).reset_index()

# ── Agrégation Signaux macro par pays ────────────────────────────
signaux_agg = df_signaux.groupby("country").agg(
    avg_attendance_index  = ("attendance_index", "mean"),
    avg_digital_search    = ("digital_search_index", "mean"),
    avg_lead_conversion   = ("lead_conversion_rate", "mean"),
    last_attendance_index = ("attendance_index", "last"),
).reset_index()

# ── Encodage ordinal Facteurs externes ────────────────────────────
# Justification : variables ordinales avec ordre naturel → encodage numérique
weather_map     = {"bad": 0, "average": 1, "good": 2, "excellent": 3}
competition_map = {"low": 0, "medium": 1, "high": 2}
price_map       = {"low": 0, "medium": 1, "high": 2}
event_neg_map   = {
    "transport_strike": -2, "rain_period": -1, "heatwave": -1,
    "none": 0, "holiday": 1, "sports_event": 2
}

df_facteurs["weather_score"]        = df_facteurs["weather_condition"].map(weather_map).fillna(1)
df_facteurs["competition_score"]    = df_facteurs["competition_level"].map(competition_map).fillna(1)
df_facteurs["price_pressure_score"] = df_facteurs["price_pressure"].map(price_map).fillna(1)
df_facteurs["event_impact_score"]   = df_facteurs["local_event"].map(event_neg_map).fillna(0)

facteurs_agg = df_facteurs.groupby(["country", "gym_id"]).agg(
    avg_temperature     = ("avg_temperature_c", "mean"),
    avg_transport_score = ("transport_access_score", "mean"),
    avg_weather_score   = ("weather_score", "mean"),
    avg_competition     = ("competition_score", "mean"),
    avg_price_pressure  = ("price_pressure_score", "mean"),
    avg_event_impact    = ("event_impact_score", "mean"),
).reset_index()

# ── Images par pays ───────────────────────────────────────────────
images_agg = df_images[["country", "mean_pixel_value", "file_size_bytes"]].copy()

# ── Merge GOLD DATA ───────────────────────────────────────────────
df_gold = df_salles.copy()
df_gold = df_gold.merge(reviews_agg,  on=["country", "gym_id"], how="left")
df_gold = df_gold.merge(campaign_agg, on=["country", "gym_id"], how="left")
df_gold = df_gold.merge(signaux_agg,  on="country",             how="left")
df_gold = df_gold.merge(facteurs_agg, on=["country", "gym_id"], how="left")
df_gold = df_gold.merge(images_agg,   on="country",             how="left")

# Imputation NA post-merge (salles sans campagne ou sans reviews)
nc = df_gold.select_dtypes(include=[np.number]).columns
df_gold[nc] = df_gold[nc].fillna(df_gold[nc].median())

print(f"  ✅ GOLD DATA : {df_gold.shape[0]} lignes × {df_gold.shape[1]} colonnes")

# ── VARIABLES DÉRIVÉES (7 variables, ≥ 5 requises) ───────────────

# VAR 1 — Score attractivité salle
# Justification : combinaison du score brut de la salle (40%), de la note client (30%)
#   et du score moyen des reviews (30%). Reflète l'attractivité perçue côté client.
df_gold["score_attractivite"] = (
    df_gold["attractiveness"]   * 0.40 +
    df_gold["rating"]           * 0.30 +
    df_gold["avg_review_score"] * 0.30
).round(3)

# VAR 2 — Score coût / valeur abonnement
# Justification : rapport attractivité sur prix. Un score élevé = bon rapport qualité-prix.
#   Utilisé pour identifier les offres à promouvoir en priorité.
df_gold["score_valeur_abonnement"] = (
    df_gold["score_attractivite"] / df_gold["monthly_price"].replace(0, np.nan)
).round(4)

# VAR 3 — Score satisfaction client
# Justification : combine le ratio d'avis positifs (50%) et la note normalisée (50%).
#   Proxy de la fidélisation client.
df_gold["score_satisfaction"] = (
    df_gold["positive_ratio"]   * 0.50 +
    df_gold["avg_review_score"] / 5.0  * 0.50
).round(3)

# VAR 4 — Impact météo sur la fréquentation
# Justification : énoncé signale explicitement la météo comme facteur clé.
#   Score météo (50%) + impact événement local (30%) - pénalité canicule (20%)
df_gold["impact_meteo"] = (
    df_gold["avg_weather_score"] * 0.50 +
    df_gold["avg_event_impact"]  * 0.30 -
    (df_gold["avg_temperature"] > 35).astype(float) * 0.20
).round(3)

# VAR 5 — Score risque baisse de fréquentation
# Justification : salle avec fort churn + forte concurrence + mauvaise météo = risque élevé.
#   Utilisé pour les alertes préventives et l'allocation budgétaire.
df_gold["score_risque"] = (
    df_gold["churn_rate"]      * 0.40 +
    df_gold["avg_competition"] / 2.0  * 0.35 +
    (1 - df_gold["avg_weather_score"] / 3.0) * 0.25
).round(3)

# VAR 6 — Score performance campagne marketing
# Justification : ROI normalisé (50%) + taux de succès (30%) + conversion (20%).
#   Guide l'allocation du budget marketing futur.
max_roi = df_gold["avg_roi"].max()
df_gold["score_campagne"] = (
    (df_gold["avg_roi"].clip(lower=0) / max(max_roi, 1)) * 0.50 +
    df_gold["success_rate"]                               * 0.30 +
    df_gold["avg_conversion_rate"].clip(upper=1)          * 0.20
).round(3)

# VAR 7 — Score global de recommandation
# Justification : synthèse pondérée de tous les axes métier.
#   C'est le score de classement final pour les recommandations.
df_gold["score_global"] = (
    df_gold["score_attractivite"]      * 0.25 +
    df_gold["score_satisfaction"]      * 0.20 +
    df_gold["score_campagne"]          * 0.20 +
    df_gold["impact_meteo"]            * 0.15 +
    df_gold["avg_attendance_index"] / 200.0 * 0.10 +
    (1 - df_gold["score_risque"])      * 0.10
).round(3)

print("\n  Variables dérivées créées :")
derived_vars = [
    "score_attractivite", "score_valeur_abonnement", "score_satisfaction",
    "impact_meteo", "score_risque", "score_campagne", "score_global"
]
for v in derived_vars:
    s = df_gold[v]
    print(f"    • {v:<35} moy={s.mean():.3f}  min={s.min():.3f}  max={s.max():.3f}")

# =============================================================================
# 📘 PARTIE E — DICTIONNAIRE DE DONNÉES
# =============================================================================

data_dict = pd.DataFrame([
    {
        "nom_technique"    : "country",
        "definition_metier": "Pays d'implantation de la salle",
        "type" : "str", "unite": "—",
        "source": "01_salles_brut",
        "regle_qualite": "8 valeurs canoniques attendues. Incohérences casse fréquentes → harmonisation obligatoire",
        "data_owner": "Direction Développement",
        "vigilance": "⚠️ 'france'/'FRANCE'/'Italia' coexistent — corriger avant tout merge clé",
    },
    {
        "nom_technique"    : "attractiveness",
        "definition_metier": "Score d'attractivité commerciale de la salle (0-10)",
        "type": "float", "unite": "score [0-10]",
        "source": "01_salles_brut",
        "regle_qualite": "Valeur ∈ [0, 10]. Outliers < 2 ou > 9.5 à investiguer",
        "data_owner": "Direction Marketing",
        "vigilance": "⚠️ Attractivité élevée ≠ fréquentation élevée — variable potentiellement biaisée",
    },
    {
        "nom_technique"    : "monthly_price",
        "definition_metier": "Prix mensuel de l'abonnement standard",
        "type": "float", "unite": "€",
        "source": "01_salles_brut",
        "regle_qualite": "Valeur > 0. Encodée en string dans la source — conversion robuste obligatoire",
        "data_owner": "Direction Finance",
        "vigilance": "Format string pouvant contenir des caractères monétaires ou des espaces",
    },
    {
        "nom_technique"    : "active_members",
        "definition_metier": "Nombre de membres actifs dans la salle",
        "type": "int", "unite": "personnes",
        "source": "01_salles_brut",
        "regle_qualite": "Valeur > 0 et ≤ capacity. Dépassement de capacité = incohérence",
        "data_owner": "Direction Opérations",
        "vigilance": "Variable cible proxy de fréquentation — snapshot ponctuel, pas un flux journalier",
    },
    {
        "nom_technique"    : "churn_rate",
        "definition_metier": "Taux de résiliation mensuel des abonnements",
        "type": "float", "unite": "ratio [0-1]",
        "source": "01_salles_brut",
        "regle_qualite": "Valeur ∈ [0, 1]. Churn > 0.3 = signal fort de problème qualité",
        "data_owner": "Direction CRM",
        "vigilance": "Corrélation négative avec satisfaction. Indicateur de risque central",
    },
    {
        "nom_technique"    : "attendance_index",
        "definition_metier": "Indice de fréquentation mensuelle (base 100)",
        "type": "float", "unite": "indice [0-∞]",
        "source": "02_signaux_frequentation",
        "regle_qualite": "Granularité : mensuelle par pays. 1 NA présent → imputer médiane",
        "data_owner": "Direction Data",
        "vigilance": "⚠️ Granularité pays uniquement — pas de niveau salle. Risque de merge incorrect",
    },
    {
        "nom_technique"    : "weather_condition",
        "definition_metier": "Condition météo générale sur la période trimestrielle",
        "type": "str (ordinal)", "unite": "catégorie : bad/average/good/excellent",
        "source": "04_facteurs_externes",
        "regle_qualite": "Normalisation casse obligatoire ('BAD' → 'bad'). Encodage ordinal requis",
        "data_owner": "Direction SI",
        "vigilance": "⚠️ Impact météo fort sur fréquentation (mentionné explicitement dans l'énoncé)",
    },
    {
        "nom_technique"    : "avg_temperature_c",
        "definition_metier": "Température moyenne sur la période en °C",
        "type": "float", "unite": "°C",
        "source": "04_facteurs_externes",
        "regle_qualite": "1 NA → imputer médiane. Températures > 40°C = canicule",
        "data_owner": "Direction SI",
        "vigilance": "Canicule (> 35°C) corrélée à baisse de fréquentation gym",
    },
    {
        "nom_technique"    : "sentiment",
        "definition_metier": "Sentiment d'un avis client (positive / negative / neutral)",
        "type": "str", "unite": "catégorie",
        "source": "03_reviews_reseaux",
        "regle_qualite": "3 valeurs attendues. Vérifier l'exhaustivité et la casse",
        "data_owner": "Direction Marketing Digital",
        "vigilance": "⚠️ Biais source : avis TikTok vs Survey ont des populations très différentes",
    },
    {
        "nom_technique"    : "roi",
        "definition_metier": "Retour sur investissement d'une campagne marketing",
        "type": "int", "unite": "€ revenu / € investi × 1000",
        "source": "06_campaign_history",
        "regle_qualite": "ROI négatif possible (campagne déficitaire). Valeurs très dispersées",
        "data_owner": "Direction Marketing",
        "vigilance": "Normaliser avant modélisation. ROI ≠ profit net",
    },
    {
        "nom_technique"    : "campaign_budget",
        "definition_metier": "Budget alloué à la campagne marketing",
        "type": "float", "unite": "€",
        "source": "06_campaign_history",
        "regle_qualite": "Valeur > 0. Présence de 'unknown' → remplacer par NaN puis imputer",
        "data_owner": "Direction Marketing",
        "vigilance": "⚠️ Valeur 'unknown' dans les données brutes — conversion robuste obligatoire",
    },
    {
        "nom_technique"    : "score_risque",
        "definition_metier": "Score de risque de baisse de fréquentation [0-1]",
        "type": "float", "unite": "score [0-1]",
        "source": "GOLD DATA — dérivée",
        "regle_qualite": "= churn×0.4 + compétition×0.35 + (1-météo)×0.25. Plus élevé = plus risqué",
        "data_owner": "Data Team",
        "vigilance": "Variable clé pour actions préventives. Seuil d'alerte recommandé : > 0.6",
    },
    {
        "nom_technique"    : "impact_meteo",
        "definition_metier": "Score d'impact météorologique sur la fréquentation",
        "type": "float", "unite": "score [-1 à 3]",
        "source": "GOLD DATA — dérivée",
        "regle_qualite": "= météo×0.5 + événement×0.3 - canicule×0.2. Positif = favorable",
        "data_owner": "Data Team",
        "vigilance": "⚠️ Ne pas promouvoir une salle si impact_meteo < 0 (météo défavorable)",
    },
])

print("\n" + "═"*60)
print("  📘  PARTIE E — DICTIONNAIRE DE DONNÉES")
print("═"*60)
print(data_dict[["nom_technique", "type", "source", "vigilance"]].to_string(index=False))
data_dict.to_csv(os.path.join(BASE, "dictionnaire_donnees.csv"), index=False, encoding="utf-8-sig")

# =============================================================================
# 📈 PARTIE F.1 — SARIMAX : PRÉVISION TEMPORELLE DE LA FRÉQUENTATION
# =============================================================================

print("\n" + "═"*60)
print("  📈  PARTIE F.1 — SARIMAX : prévision fréquentation par pays")
print("═"*60)
print("""
Justification du choix SARIMAX (demande explicite du professeur) :
  → df_signaux est une vraie série temporelle mensuelle par pays sur
    2022-2025 : c'est la seule donnée du jeu qui a une structure
    temporelle réellement exploitable (tendance + saisonnalité).
  → SARIMAX modélise :
       S : Seasonal      → saisonnalité annuelle (ordre saisonnier, période 12)
       AR : AutoRegressive → dépendance aux valeurs passées de la série
       I  : Integrated    → différenciation pour gérer la non-stationnarité
       MA : Moving Average→ dépendance aux erreurs passées
       X  : eXogenous     → variables externes (digital_search_index,
                             lead_conversion_rate) qui influencent la
                             fréquentation sans être elles-mêmes prédites
  → RandomForest / GradientBoosting (Partie F.2) restent utilisés en
    complément pour le SCORING salle-level (cross-sectionnel, nécessaire
    à la recommandation Partie G), mais ne modélisent pas la dynamique
    temporelle. Les deux approches sont complémentaires, pas redondantes :
    SARIMAX répond à "comment évolue la fréquentation du pays dans le
    temps ?", RF/GB répond à "quelle salle recommander aujourd'hui ?".
""")

# ── Détection robuste de la colonne date dans df_signaux ────────────
DATE_CANDIDATES = ["date", "month", "period", "year_month", "ds", "snapshot_date", "mois"]
date_col = next((c for c in DATE_CANDIDATES if c in df_signaux.columns), None)
if date_col is None:
    # Dernier recours : colonne object majoritairement convertible en datetime
    for c in df_signaux.columns:
        if df_signaux[c].dtype == object:
            parsed = pd.to_datetime(df_signaux[c], errors="coerce")
            if parsed.notna().mean() > 0.9:
                date_col = c
                break

sarimax_results   = {}
sarimax_forecasts = []
N_TEST = 6  # nombre de mois en test (split temporel strict, jamais de shuffle)

if date_col is None:
    print("  ⚠️  Aucune colonne date détectée dans df_signaux (02_signaux_frequentation).")
    print("      → Adapter DATE_CANDIDATES avec le nom exact de la colonne temporelle.")
else:
    print(f"  Colonne temporelle détectée : '{date_col}'")
    df_signaux[date_col] = pd.to_datetime(df_signaux[date_col], errors="coerce")
    df_ts = df_signaux.dropna(subset=[date_col]).sort_values(["country", date_col]).copy()

    EXOG_COLS = [c for c in ["digital_search_index", "lead_conversion_rate"] if c in df_ts.columns]
    print(f"  Variables exogènes utilisées : {EXOG_COLS}")

    for country, g in df_ts.groupby("country"):
        g = g.set_index(date_col).asfreq("MS")  # force une fréquence mensuelle régulière
        g["attendance_index"] = g["attendance_index"].interpolate(limit_direction="both")
        for c in EXOG_COLS:
            g[c] = g[c].interpolate(limit_direction="both")

        if len(g) < N_TEST + 12:
            print(f"  ⚠️  {country} : historique trop court ({len(g)} mois) pour une "
                  f"saisonnalité annuelle — ignoré")
            continue

        y_ts    = g["attendance_index"]
        exog_ts = g[EXOG_COLS] if EXOG_COLS else None

        y_train, y_test = y_ts.iloc[:-N_TEST], y_ts.iloc[-N_TEST:]
        if exog_ts is not None:
            exog_train, exog_test = exog_ts.iloc[:-N_TEST], exog_ts.iloc[-N_TEST:]
        else:
            exog_train, exog_test = None, None

        # ── Petite recherche d'ordre (p,d,q) par AIC — grille restreinte ──
        # Justification : un grid search exhaustif serait trop coûteux ; une
        # grille restreinte (0-2) suffit à illustrer la démarche de sélection
        # de modèle par critère d'information (AIC) plutôt qu'un ordre fixe
        # choisi arbitrairement.
        best_aic, best_order, best_fit = np.inf, None, None
        for p in (0, 1, 2):
            for d in (0, 1):
                for q in (0, 1, 2):
                    try:
                        m = SARIMAX(
                            y_train, exog=exog_train,
                            order=(p, d, q), seasonal_order=(1, 1, 1, 12),
                            enforce_stationarity=False, enforce_invertibility=False,
                        ).fit(disp=False)
                        if m.aic < best_aic:
                            best_aic, best_order, best_fit = m.aic, (p, d, q), m
                    except Exception:
                        continue

        if best_fit is None:
            print(f"  ⚠️  {country} : SARIMAX n'a pas convergé — ignoré")
            continue

        pred = best_fit.get_forecast(steps=N_TEST, exog=exog_test).predicted_mean

        # ── Baseline naïve saisonnière : valeur du même mois N-12 ────────
        # Justification : baseline de référence classique en série temporelle
        # saisonnière, plus exigeante qu'une simple moyenne.
        naive = y_ts.shift(12).reindex(y_test.index)
        naive = naive.fillna(y_train.mean())

        mae_model  = mean_absolute_error(y_test, pred)
        rmse_model = np.sqrt(mean_squared_error(y_test, pred))
        mape_model = float((np.abs((y_test - pred) / y_test.replace(0, np.nan))).mean() * 100)
        mae_naive  = mean_absolute_error(y_test, naive)

        sarimax_results[country] = {
            "order": best_order, "aic": best_aic,
            "mae": mae_model, "rmse": rmse_model, "mape": mape_model,
            "mae_naive": mae_naive, "model": best_fit,
        }

        for d_, real_, pred_ in zip(y_test.index, y_test.values, pred.values):
            sarimax_forecasts.append({
                "country": country, "date": d_, "real": real_, "predicted": pred_,
            })

    if sarimax_results:
        print(f"\n  {'Pays':<12} {'Ordre (p,d,q)':>14} {'AIC':>9} {'MAE':>8} {'RMSE':>8} {'MAPE%':>7} {'MAE naïf':>10}")
        print("  " + "─"*72)
        for country, r in sarimax_results.items():
            marker = " 🏆" if r["mae"] < r["mae_naive"] else " ⚠️"
            print(f"  {country:<12} {str(r['order']):>14} {r['aic']:>9.1f} {r['mae']:>8.1f} "
                  f"{r['rmse']:>8.1f} {r['mape']:>7.1f} {r['mae_naive']:>10.1f}{marker}")

        n_better = sum(1 for r in sarimax_results.values() if r["mae"] < r["mae_naive"])
        print(f"\n  ✅ SARIMAX bat la baseline naïve saisonnière sur {n_better}/{len(sarimax_results)} pays")
        print("  ℹ️  🏆 = SARIMAX meilleur que le naïf | ⚠️ = à challenger (historique court ou peu de saisonnalité)")

        df_sarimax_forecast = pd.DataFrame(sarimax_forecasts)
        df_sarimax_forecast.to_csv(
            os.path.join(BASE, "sarimax_forecast_frequentation.csv"),
            index=False, encoding="utf-8-sig"
        )
        print(f"\n  💾 Export : sarimax_forecast_frequentation.csv ({len(df_sarimax_forecast)} lignes)")
    else:
        print("  ⚠️  Aucun pays n'a pu être modélisé en SARIMAX (historique insuffisant ou non convergent).")

# =============================================================================
# 🤖 PARTIE F.2 — RANDOM FOREST / GRADIENT BOOSTING (SCORING SALLE-LEVEL)
# =============================================================================

print("\n" + "═"*60)
print("  🤖  PARTIE F.2 — Scoring salle-level (cross-sectionnel)")
print("═"*60)
print("  ℹ️  Ce modèle ne remplace pas SARIMAX : il répond à un besoin différent")
print("      (classement des salles à un instant T pour la recommandation G),")
print("      sur des données non temporelles (une ligne = une salle).")

# Encodage variables catégorielles nominales
le = LabelEncoder()
df_gold["club_type_enc"]    = le.fit_transform(df_gold["club_type"].astype(str))
df_gold["main_concept_enc"] = le.fit_transform(df_gold["main_concept"].astype(str))

# Variable cible
# Justification : active_members est le seul volume disponible → proxy de fréquentation
TARGET = "active_members"

FEATURES = [
    # Caractéristiques salle
    "attractiveness", "monthly_price", "capacity",
    "avg_session_duration_min", "opening_hours_week", "churn_rate",
    "club_type_enc", "main_concept_enc",
    # Satisfaction et reviews
    "rating", "avg_review_score", "review_count",
    "positive_ratio", "negative_ratio",
    # Performance campagnes
    "avg_roi", "avg_conversion_rate", "success_rate",
    # Signaux macro pays
    "avg_attendance_index", "avg_digital_search", "avg_lead_conversion",
    # Facteurs externes
    "avg_temperature", "avg_transport_score", "avg_weather_score",
    "avg_competition", "avg_price_pressure", "avg_event_impact",
    # Variables dérivées GOLD DATA
    "score_attractivite", "score_valeur_abonnement", "score_satisfaction",
    "impact_meteo", "score_risque", "score_campagne", "score_global",
    # Features visuelles
    "mean_pixel_value",
]
FEATURES = [f for f in FEATURES if f in df_gold.columns]
print(f"  Features utilisées : {len(FEATURES)}")

X = df_gold[FEATURES].copy()
y = df_gold[TARGET].copy()

# ── Split temporel ────────────────────────────────────────────────
# Justification : données temporelles → split ordonné, pas de shuffle
# (évite la fuite d'information des données futures vers le train)
split_idx = int(len(df_gold) * 0.80)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
print(f"  Split temporel : train={len(X_train)} | test={len(X_test)}")

# ── Baseline 1 : prédiction par la moyenne ───────────────────────
# Justification : modèle naïf de référence, impossible à faire moins bien
pred_b1 = np.full(len(y_test), y_train.mean())
mae_b1  = mean_absolute_error(y_test, pred_b1)
r2_b1   = r2_score(y_test, pred_b1)

# ── Baseline 2 : régression linéaire simple (capacity) ───────────
# Justification : la capacité est le prédicteur le plus intuitif des membres
bl2 = LinearRegression()
bl2.fit(X_train[["capacity"]], y_train)
pred_b2 = bl2.predict(X_test[["capacity"]])
mae_b2  = mean_absolute_error(y_test, pred_b2)
r2_b2   = r2_score(y_test, pred_b2)

# ── Modèles avancés ───────────────────────────────────────────────
models_to_train = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=10,
        min_samples_leaf=2, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05,
        max_depth=4, random_state=42
    ),
}

results = {}
for name, model in models_to_train.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    results[name] = {
        "model": model,
        "pred" : pred,
        "mae"  : mean_absolute_error(y_test, pred),
        "rmse" : np.sqrt(mean_squared_error(y_test, pred)),
        "r2"   : r2_score(y_test, pred),
    }

# ── Tableau comparatif ────────────────────────────────────────────
print(f"\n  {'Modèle':<30} {'MAE':>8} {'RMSE':>8} {'R²':>7}")
print("  " + "─"*57)
print(f"  {'Baseline — Moyenne':<30} {mae_b1:>8.1f} {'—':>8} {r2_b1:>7.3f}")
print(f"  {'Baseline — LinReg (capacity)':<30} {mae_b2:>8.1f} {'—':>8} {r2_b2:>7.3f}")
for name, r in results.items():
    marker = " 🏆" if name == min(results, key=lambda k: results[k]["mae"]) else ""
    print(f"  {name:<30} {r['mae']:>8.1f} {r['rmse']:>8.1f} {r['r2']:>7.3f}{marker}")

best_name  = min(results, key=lambda k: results[k]["mae"])
best_model = results[best_name]["model"]
print(f"\n  Meilleur modèle sélectionné : {best_name}")

# ── Importance des features ───────────────────────────────────────
if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.feature_importances_, index=FEATURES)
    print("\n  🔍 Top 10 features :")
    for feat, val in imp.sort_values(ascending=False).head(10).items():
        bar = "█" * max(1, int(val * 300))
        print(f"     {feat:<35} {val:.4f}  {bar}")

# Prédictions sur l'ensemble pour la recommandation
df_gold["predicted_members"] = best_model.predict(X)

# =============================================================================
# 🎯 PARTIE G — RECOMMANDATION MÉTIER
# =============================================================================

print("\n" + "═"*60)
print("  🎯  PARTIE G — RECOMMANDATION MÉTIER PAR PAYS")
print("═"*60)

# Contraintes énoncé :
#   - Maximum 5 recommandations par pays
#   - Ne pas promouvoir en cas de mauvaise météo (weather_score ≤ 0.5)
#   - Ne pas promouvoir si perception négative > 50%
#   - Budget limité → prioriser salles avec fort score_campagne

METEO_MIN    = 0.5   # avg_weather_score minimum pour promouvoir
NEGATIVE_MAX = 0.50  # ratio avis négatifs maximum toléré
TOP_N        = 5     # maximum de recommandations par pays

reco_cols = [
    "country", "gym_id", "city_code", "club_type", "main_concept",
    "score_global", "score_attractivite", "score_satisfaction",
    "impact_meteo", "score_risque", "score_campagne",
    "avg_weather_score", "negative_ratio",
    "monthly_price", "avg_roi", "predicted_members",
]
df_reco = df_gold[[c for c in reco_cols if c in df_gold.columns]].copy()

# Application des filtres
df_reco_ok = df_reco[
    (df_reco["avg_weather_score"] >= METEO_MIN) &
    (df_reco["negative_ratio"]    <= NEGATIVE_MAX)
].copy()

# Top N par pays trié par score_global
df_top = (
    df_reco_ok
    .sort_values("score_global", ascending=False)
    .groupby("country")
    .head(TOP_N)
    .reset_index(drop=True)
)

print(f"\n  Filtres : météo ≥ {METEO_MIN} | avis négatifs ≤ {NEGATIVE_MAX*100:.0f}%")
print(f"  Salles retenues : {len(df_reco_ok)} / {len(df_reco)} → Top {TOP_N}/pays")

print(f"\n  {'Pays':<12} {'Gym':>8} {'Ville':>10} {'Type':<18} {'Score':>7} {'Météo':>6} {'Risque':>7}")
print("  " + "─"*72)
for _, r in df_top.iterrows():
    print(f"  {r['country']:<12} {r['gym_id']:>8} {r['city_code']:>10} "
          f"{str(r.get('club_type',''))[:18]:<18} {r['score_global']:>7.3f} "
          f"{r['avg_weather_score']:>6.1f} {r['score_risque']:>7.3f}")

# Salles à risque élevé (action préventive recommandée)
df_alerte = df_gold[df_gold["score_risque"] > 0.60][
    ["country", "gym_id", "score_risque", "churn_rate", "avg_weather_score", "negative_ratio"]
].sort_values("score_risque", ascending=False)

print(f"\n  ⚠️  {len(df_alerte)} salle(s) en alerte risque (score_risque > 0.60) :")
if len(df_alerte):
    print(df_alerte.to_string(index=False))

# =============================================================================
# 💾 EXPORTS FINAUX
# =============================================================================

df_gold.to_csv(os.path.join(BASE, "gold_data.csv"),
               index=False, encoding="utf-8-sig")
df_top.to_csv(os.path.join(BASE, "recommandations.csv"),
              index=False, encoding="utf-8-sig")

print("\n" + "═"*60)
print("  💾  EXPORTS")
print("═"*60)
print(f"  → gold_data.csv                      ({df_gold.shape[0]} lignes × {df_gold.shape[1]} col.)")
print(f"  → recommandations.csv                ({len(df_top)} salles recommandées)")
print(f"  → dictionnaire_donnees.csv            (13 variables documentées)")
if sarimax_results:
    print(f"  → sarimax_forecast_frequentation.csv ({len(sarimax_forecasts)} lignes, "
          f"{len(sarimax_results)} pays modélisés)")
print("═"*60)