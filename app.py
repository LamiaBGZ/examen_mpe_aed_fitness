"""
=============================================================================
DASHBOARD DIRECTION — Chaîne Fitness Internationale
Examen Final — Master Gouvernance Data & IA
=============================================================================
Sources de données attendues (dossier ./data/) :
  - gold_data.csv                     (GOLD DATA salle-level)
  - recommandations.csv               (Top N salles recommandées par pays)
  - sarimax_forecast_frequentation.csv (prévisions SARIMAX pays-level)

Lancement :
    streamlit run app.py

Style : sobre et professionnel (inspiré Power BI / Tableau d'entreprise)
  - Fond blanc, contenu en noir/gris, bleu réservé aux titres
  - Aucun encadré coloré, aucune carte "startup"
=============================================================================
"""

import os
import io
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from fpdf import FPDF

# =============================================================================
# 1. CONFIGURATION GÉNÉRALE
# =============================================================================

st.set_page_config(
    page_title="Fitness Group — Dashboard Direction",
    page_icon="🏋️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = "data"
FILES = {
    "gold":     "gold_data.csv",
    "reco":     "recommandations.csv",
    "forecast": "sarimax_forecast_frequentation.csv",
}

# Palette unique : bleu corporate (titres uniquement) + nuances de gris/bleu
# pour les graphiques. Pas de couleurs vives, pas d'encadrés colorés.
COLOR_TITLE      = "#1B3A5C"   # bleu marine — titres et libellés de section
COLOR_TEXT       = "#2B2B2B"   # gris très foncé — texte courant
COLOR_TEXT_SOFT  = "#6B6B6B"   # gris moyen — texte secondaire / captions
COLOR_BORDER     = "#D9D9D9"   # gris clair — séparateurs
SEQ_BLUES_GRAYS  = ["#1B3A5C", "#3D6A91", "#7FA8C9", "#A9C4DA",
                    "#8C8C8C", "#B5B5B5", "#D9D9D9"]
SEQ_RISK         = ["#1B3A5C", "#8C8C8C", "#B5453B"]  # bleu / gris / rouge sourd (alerte)

px.defaults.color_discrete_sequence = SEQ_BLUES_GRAYS
px.defaults.template = "plotly_white"


# =============================================================================
# 2. STYLE — CSS SOBRE / PROFESSIONNEL (type Power BI / Tableau entreprise)
# =============================================================================

def inject_css() -> None:
    st.markdown(f"""
    <style>
        /* ---- Fond et police générale ---- */
        .stApp {{
            background-color: #FFFFFF;
            color: {COLOR_TEXT};
            font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
        }}

        /* ---- Titres : bleu uniquement ---- */
        h1, h2, h3 {{
            color: {COLOR_TITLE} !important;
            font-weight: 600;
            letter-spacing: 0.2px;
        }}
        h4, h5, h6 {{
            color: {COLOR_TEXT} !important;
            font-weight: 600;
        }}

        /* ---- Texte courant ---- */
        p, span, label, div, li {{
            color: {COLOR_TEXT};
        }}

        /* ---- Sidebar : gris très clair, sobre ---- */
        section[data-testid="stSidebar"] {{
            background-color: #F5F5F5;
            border-right: 1px solid {COLOR_BORDER};
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {{
            color: {COLOR_TITLE} !important;
        }}

        /* ---- Séparateurs ---- */
        hr {{
            border-top: 1px solid {COLOR_BORDER};
        }}

        /* ---- KPI (st.metric) : pas d'encadré coloré, juste une bordure fine ---- */
        div[data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid {COLOR_BORDER};
            border-radius: 2px;
            padding: 10px 14px;
        }}
        div[data-testid="stMetricValue"] {{
            color: {COLOR_TITLE};
            font-weight: 700;
        }}
        div[data-testid="stMetricLabel"] {{
            color: {COLOR_TEXT_SOFT};
        }}

        /* ---- Boutons : sobres, gris/bleu, pas de rouge Streamlit par défaut ---- */
        .stButton button, .stDownloadButton button {{
            background-color: #FFFFFF;
            color: {COLOR_TITLE};
            border: 1px solid {COLOR_TITLE};
            border-radius: 2px;
            font-weight: 500;
        }}
        .stButton button:hover, .stDownloadButton button:hover {{
            background-color: {COLOR_TITLE};
            color: #FFFFFF;
        }}

        /* ---- Tableaux ---- */
        .stDataFrame {{
            border: 1px solid {COLOR_BORDER};
        }}

        /* ---- Onglets ---- */
        button[data-baseweb="tab"] {{
            color: {COLOR_TEXT_SOFT};
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {COLOR_TITLE} !important;
            border-bottom-color: {COLOR_TITLE} !important;
        }}

        /* ---- Bloc d'insight (texte uniquement, pas de fond coloré) ---- */
        .insight-block {{
            border-left: 3px solid {COLOR_TITLE};
            padding-left: 14px;
            margin: 6px 0 16px 0;
            color: {COLOR_TEXT};
        }}
        .insight-title {{
            color: {COLOR_TITLE};
            font-weight: 600;
            font-size: 0.95rem;
        }}
        .caption-soft {{
            color: {COLOR_TEXT_SOFT};
            font-size: 0.85rem;
        }}
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# 3. CHARGEMENT DES DONNÉES
# =============================================================================

@st.cache_data
def _read_csv(path_or_buffer):
    return pd.read_csv(path_or_buffer)


def load_dataset(key: str, label: str) -> pd.DataFrame | None:
    """
    Charge un dataset depuis ./data/, avec repli sur un uploader manuel
    dans la sidebar si le fichier par défaut est absent. Permet de
    déployer le dashboard même sans réorganiser les fichiers sources.
    """
    fname = FILES[key]
    default_path = os.path.join(DATA_DIR, fname)

    if os.path.exists(default_path):
        return _read_csv(default_path)

    uploaded = st.sidebar.file_uploader(f"📂 Charger {fname}", type="csv", key=f"upload_{key}")
    if uploaded is not None:
        return _read_csv(uploaded)

    return None


# =============================================================================
# 4. FONCTIONS UTILITAIRES (exports, KPI, insights)
# =============================================================================

def kpi_block(label: str, value: str, help_text: str = "") -> None:
    st.metric(label=label, value=value, help=help_text)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def df_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
    return buffer.getvalue()


def reco_to_pdf_bytes(df: pd.DataFrame, title: str = "Recommandations salles - Fitness Group") -> bytes:
    """
    Génère un export PDF simple et sobre des recommandations
    (utilisé pour la diffusion en comité de direction).
    Note : les polices core de fpdf2 (Helvetica) sont en latin-1 ;
    on évite donc les caractères typographiques (tirets cadratins, emojis)
    dans le contenu injecté dans le PDF.
    """
    from fpdf.enums import XPos, YPos

    pdf = FPDF(orientation="L", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(0, 6, f"Genere le {datetime.now().strftime('%d/%m/%Y %H:%M')}",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(4)

    cols = list(df.columns)
    col_width = 277 / max(len(cols), 1)

    def clean(val) -> str:
        """Convertit en str et reste compatible latin-1 (police core PDF)."""
        s = str(val)
        return s.encode("latin-1", errors="replace").decode("latin-1")

    pdf.set_font("Helvetica", "B", 8)
    for c in cols:
        pdf.cell(col_width, 7, clean(c)[:18], border=1)
    pdf.ln()

    pdf.set_font("Helvetica", "", 8)
    for _, row in df.iterrows():
        for c in cols:
            val = row[c]
            if isinstance(val, float):
                val = f"{val:.2f}"
            pdf.cell(col_width, 6, clean(val)[:18], border=1)
        pdf.ln()

    return bytes(pdf.output())


def download_row(df: pd.DataFrame, base_name: str, with_pdf: bool = False) -> None:
    """Ligne standard de boutons de téléchargement (CSV / Excel / PDF optionnel)."""
    cols = st.columns(3 if with_pdf else 2)
    with cols[0]:
        st.download_button(
            "⬇️ Télécharger CSV", data=df_to_csv_bytes(df),
            file_name=f"{base_name}.csv", mime="text/csv",
            width="stretch",
        )
    with cols[1]:
        st.download_button(
            "⬇️ Télécharger Excel", data=df_to_excel_bytes(df),
            file_name=f"{base_name}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            width="stretch",
        )
    if with_pdf:
        with cols[2]:
            st.download_button(
                "⬇️ Export PDF", data=reco_to_pdf_bytes(df),
                file_name=f"{base_name}.pdf", mime="application/pdf",
                width="stretch",
            )


def insight(title: str, text: str) -> None:
    st.markdown(
        f"""<div class="insight-block">
                <div class="insight-title">{title}</div>
                <div>{text}</div>
            </div>""",
        unsafe_allow_html=True,
    )


# =============================================================================
# 5. PAGE 1 — EXECUTIVE VIEW
# =============================================================================

def page_executive(df_gold: pd.DataFrame) -> None:
    st.title("Vue Exécutive")
    st.caption("Synthèse à destination du comité de direction (CEO, Marketing, Opérations, Data Office)")
    st.markdown("---")

    # ---- KPI principaux ----
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_block("Salles (total)", f"{len(df_gold):,}".replace(",", " "))
    with c2:
        kpi_block("Membres actifs (total)", f"{int(df_gold['active_members'].sum()):,}".replace(",", " "))
    with c3:
        kpi_block("Churn moyen", f"{df_gold['churn_rate'].mean()*100:.1f} %")
    with c4:
        kpi_block("Score global moyen", f"{df_gold['score_global'].mean():.2f}")
    with c5:
        roi_col = "avg_roi" if "avg_roi" in df_gold.columns else None
        kpi_block("ROI moyen campagnes", f"{df_gold[roi_col].mean():.0f}" if roi_col else "N/A")

    st.markdown("---")

    # ---- Visualisations ----
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Répartition des salles par pays")
        rep = df_gold["country"].value_counts().reset_index()
        rep.columns = ["country", "nb_salles"]
        fig = px.bar(rep, x="country", y="nb_salles",
                     color_discrete_sequence=[COLOR_TITLE])
        fig.update_layout(margin=dict(t=10, b=10), yaxis_title="Nombre de salles", xaxis_title="")
        st.plotly_chart(fig, width="stretch")

    with col_right:
        st.subheader("Top pays par fréquentation")
        freq_col = "active_members"
        top_freq = (df_gold.groupby("country")[freq_col].sum()
                    .sort_values(ascending=False).reset_index())
        fig = px.bar(top_freq, x="country", y=freq_col,
                     color_discrete_sequence=[COLOR_TITLE])
        fig.update_layout(margin=dict(t=10, b=10), yaxis_title="Membres actifs (somme)", xaxis_title="")
        st.plotly_chart(fig, width="stretch")

    col_left2, col_right2 = st.columns(2)

    with col_left2:
        st.subheader("Top pays par score global")
        top_score = (df_gold.groupby("country")["score_global"].mean()
                     .sort_values(ascending=False).reset_index())
        fig = px.bar(top_score, x="country", y="score_global",
                     color_discrete_sequence=[COLOR_TITLE])
        fig.update_layout(margin=dict(t=10, b=10), yaxis_title="Score global moyen", xaxis_title="")
        st.plotly_chart(fig, width="stretch")

    with col_right2:
        st.subheader("Vue comparative par pays")
        st.caption("Pas de coordonnées géographiques dans les données sources → "
                    "comparaison multi-indicateurs (bulle = volume de membres actifs)")
        comp = df_gold.groupby("country").agg(
            churn_rate=("churn_rate", "mean"),
            score_global=("score_global", "mean"),
            active_members=("active_members", "sum"),
        ).reset_index()
        fig = px.scatter(
            comp, x="churn_rate", y="score_global", size="active_members",
            text="country", color="score_global",
            color_continuous_scale=["#B5B5B5", COLOR_TITLE],
        )
        fig.update_traces(textposition="top center")
        fig.update_layout(margin=dict(t=10, b=10),
                           xaxis_title="Churn moyen", yaxis_title="Score global moyen")
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    # ---- Insights automatiques ----
    st.subheader("Insights automatiques")

    by_country = df_gold.groupby("country").agg(
        score_global=("score_global", "mean"),
        score_risque=("score_risque", "mean"),
        avg_attendance_index=("avg_attendance_index", "mean") if "avg_attendance_index" in df_gold.columns else ("score_global", "mean"),
    ).reset_index()

    best_country = by_country.sort_values("score_global", ascending=False).iloc[0]
    risk_country = by_country.sort_values("score_risque", ascending=False).iloc[0]

    # Potentiel = score global élevé mais fréquentation actuelle relativement faible
    by_country["potentiel"] = by_country["score_global"] - by_country["avg_attendance_index"] / by_country["avg_attendance_index"].max()
    potential_country = by_country.sort_values("potentiel", ascending=False).iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        insight("🏆 Meilleur pays", f"<b>{best_country['country']}</b> — score global moyen "
                                     f"{best_country['score_global']:.2f}, le plus élevé du portefeuille.")
    with c2:
        insight("⚠️ Pays à risque", f"<b>{risk_country['country']}</b> — score de risque moyen "
                                     f"{risk_country['score_risque']:.2f}. Surveillance recommandée "
                                     f"(churn, météo, concurrence).")
    with c3:
        insight("📈 Pays à fort potentiel", f"<b>{potential_country['country']}</b> — bon score global "
                                            f"rapporté à une fréquentation actuelle encore modérée. "
                                            f"Marge de croissance identifiée.")

    # ---- Résumé exécutif généré automatiquement ----
    st.markdown("---")
    st.subheader("Résumé exécutif")
    summary = (
        f"Le portefeuille compte **{len(df_gold)} salles** réparties sur "
        f"**{df_gold['country'].nunique()} pays**, pour un total de "
        f"**{int(df_gold['active_members'].sum()):,}** membres actifs. "
        f"Le churn moyen s'établit à **{df_gold['churn_rate'].mean()*100:.1f}%** et le score global "
        f"moyen à **{df_gold['score_global'].mean():.2f}**. "
        f"**{best_country['country']}** se distingue comme le marché le plus performant, tandis que "
        f"**{risk_country['country']}** nécessite une attention particulière sur le plan du risque. "
        f"**{potential_country['country']}** présente le meilleur potentiel de croissance relatif."
    ).replace(",", " ")
    st.markdown(summary)


# =============================================================================
# 6. PAGE 2 — DATA QUALITY
# =============================================================================

def page_quality(df_gold: pd.DataFrame) -> None:
    st.title("Qualité des données")
    st.caption("Indicateurs de fiabilisation calculés sur la GOLD DATA (post-nettoyage)")
    st.markdown("---")

    n_rows, n_cols = df_gold.shape
    n_cells = n_rows * n_cols
    n_missing = df_gold.isnull().sum().sum()
    completeness = 1 - (n_missing / n_cells) if n_cells else 0
    n_numeric = len(df_gold.select_dtypes(include=[np.number]).columns)
    n_categorical = len(df_gold.select_dtypes(include=["object", "category"]).columns)
    n_duplicates = df_gold.duplicated().sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: kpi_block("Lignes", f"{n_rows:,}".replace(",", " "))
    with c2: kpi_block("Colonnes", f"{n_cols}")
    with c3: kpi_block("Taux de complétude", f"{completeness*100:.1f} %")
    with c4: kpi_block("Variables numériques", f"{n_numeric}")
    with c5: kpi_block("Variables catégorielles", f"{n_categorical}")

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Valeurs manquantes par variable")
        na_pct = (df_gold.isnull().mean() * 100).sort_values(ascending=False)
        na_pct = na_pct[na_pct > 0]
        if len(na_pct):
            fig = px.bar(na_pct.reset_index().rename(columns={"index": "variable", 0: "pct_na"}),
                         x="pct_na", y="variable", orientation="h",
                         color_discrete_sequence=[COLOR_TITLE])
            fig.update_layout(margin=dict(t=10, b=10), xaxis_title="% de valeurs manquantes", yaxis_title="")
            st.plotly_chart(fig, width="stretch")
        else:
            st.markdown("✅ Aucune valeur manquante détectée sur la GOLD DATA.")

    with col_right:
        st.subheader("Répartition des types de variables")
        type_df = pd.DataFrame({
            "type": ["Numériques", "Catégorielles"],
            "count": [n_numeric, n_categorical],
        })
        fig = px.bar(type_df, x="type", y="count",
                     color="type", color_discrete_sequence=[COLOR_TITLE, "#8C8C8C"])
        fig.update_layout(margin=dict(t=10, b=10), showlegend=False, yaxis_title="Nombre de colonnes", xaxis_title="")
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")
    st.subheader("Doublons")
    kpi_block("Lignes dupliquées", f"{n_duplicates}")

    st.markdown("---")
    st.subheader("Gouvernance des données")
    st.markdown(f"""
- **Pourquoi une couche GOLD ?** Les données brutes (salles, signaux, reviews, facteurs externes,
  campagnes) présentent des incohérences de casse, des types mal formés et des valeurs manquantes.
  La GOLD DATA constitue la source unique fiabilisée, documentée et exploitable par tous les métiers
  (Marketing, Opérations, Finance), évitant les recalculs divergents.
- **Indicateurs de fiabilisation suivis ici :** taux de complétude, doublons, cohérence des types
  (numérique vs catégoriel), traçabilité des règles de transformation (cf. dictionnaire de données).
- **Limite à garder en tête :** un taux de complétude élevé ne garantit pas l'exactitude métier des
  valeurs (ex. un score peut être complet mais biaisé) — la qualité de la donnée se pilote en continu,
  pas uniquement au chargement.
""")


# =============================================================================
# 7. PAGE 3 — FORECAST (SARIMAX)
# =============================================================================

def page_forecast(df_forecast: pd.DataFrame) -> None:
    st.title("Prévision de fréquentation (SARIMAX)")
    st.caption("Prévisions pays-level issues du modèle SARIMAX (split temporel, sans shuffle)")
    st.markdown("---")

    df_forecast = df_forecast.copy()
    df_forecast["date"] = pd.to_datetime(df_forecast["date"])

    # ---- Filtres ----
    f1, f2 = st.columns([1, 2])
    with f1:
        countries = sorted(df_forecast["country"].unique())
        selected_country = st.selectbox("Pays", countries)
    with f2:
        min_d, max_d = df_forecast["date"].min(), df_forecast["date"].max()
        date_range = st.slider(
            "Période", min_value=min_d.to_pydatetime(), max_value=max_d.to_pydatetime(),
            value=(min_d.to_pydatetime(), max_d.to_pydatetime()), format="MM/YYYY",
        )

    mask = (
        (df_forecast["country"] == selected_country) &
        (df_forecast["date"] >= date_range[0]) &
        (df_forecast["date"] <= date_range[1])
    )
    sub = df_forecast.loc[mask].sort_values("date")

    if sub.empty:
        st.warning("Aucune donnée pour ce pays / cette période.")
        return

    st.markdown("---")

    # ---- Courbe réelle vs prédite ----
    st.subheader("Fréquentation réelle vs prédite")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sub["date"], y=sub["real"], mode="lines+markers",
                              name="Réelle", line=dict(color=COLOR_TITLE, width=2)))
    fig.add_trace(go.Scatter(x=sub["date"], y=sub["predicted"], mode="lines+markers",
                              name="Prédite (SARIMAX)", line=dict(color="#8C8C8C", width=2, dash="dash")))
    fig.update_layout(margin=dict(t=10, b=10), xaxis_title="", yaxis_title="Indice de fréquentation",
                       template="plotly_white",
                       legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, width="stretch")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Erreur de prévision")
        sub["erreur"] = sub["real"] - sub["predicted"]
        fig = px.bar(sub, x="date", y="erreur", color_discrete_sequence=[COLOR_TITLE])
        fig.add_hline(y=0, line_color="#8C8C8C", line_width=1)
        fig.update_layout(margin=dict(t=10, b=10), yaxis_title="Réel − Prédit", xaxis_title="")
        st.plotly_chart(fig, width="stretch")

    with col_right:
        st.subheader("Tendance de fréquentation")
        fig = px.scatter(sub, x="date", y="real", trendline="ols",
                          color_discrete_sequence=[COLOR_TITLE])
        fig.update_layout(margin=dict(t=10, b=10), yaxis_title="Fréquentation réelle", xaxis_title="")
        st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    # ---- Métriques d'erreur ----
    mae = (sub["real"] - sub["predicted"]).abs().mean()
    rmse = np.sqrt(((sub["real"] - sub["predicted"]) ** 2).mean())
    mape = (((sub["real"] - sub["predicted"]).abs() / sub["real"].replace(0, np.nan)).mean()) * 100

    c1, c2, c3 = st.columns(3)
    with c1: kpi_block("MAE", f"{mae:.1f}")
    with c2: kpi_block("RMSE", f"{rmse:.1f}")
    with c3: kpi_block("MAPE", f"{mape:.1f} %")

    st.markdown("---")

    # ---- Interprétation métier automatique ----
    st.subheader("Interprétation métier")
    trend_slope = np.polyfit(range(len(sub)), sub["real"], 1)[0] if len(sub) > 1 else 0
    trend_txt = "en hausse" if trend_slope > 0 else ("en baisse" if trend_slope < 0 else "stable")
    quality_txt = (
        "fiable (erreur de prévision faible)" if mape < 10 else
        "acceptable mais à surveiller" if mape < 20 else
        "peu fiable sur cette période — privilégier un avis métier complémentaire"
    )
    insight(
        f"Lecture automatique — {selected_country}",
        f"La fréquentation est <b>{trend_txt}</b> sur la période sélectionnée. "
        f"La prévision SARIMAX est jugée <b>{quality_txt}</b> (MAPE = {mape:.1f}%). "
        f"{'Une allocation marketing proactive peut être envisagée.' if trend_slope > 0 and mape < 15 else 'Une vérification des facteurs externes (météo, concurrence) est recommandée avant arbitrage budgétaire.'}"
    )


# =============================================================================
# 8. PAGE 4 — RECOMMANDATIONS
# =============================================================================

def page_reco(df_reco: pd.DataFrame) -> None:
    st.title("Recommandations salles")
    st.caption("Salles prioritaires par pays, sous contraintes météo et budget marketing")
    st.markdown("---")

    # ---- Filtres ----
    f1, f2 = st.columns(2)
    with f1:
        countries = sorted(df_reco["country"].unique())
        sel_countries = st.multiselect("Pays", countries, default=countries)
    with f2:
        if "club_type" in df_reco.columns:
            types_ = sorted(df_reco["club_type"].dropna().unique())
            sel_types = st.multiselect("Type de salle", types_, default=types_)
        else:
            sel_types = None

    sub = df_reco[df_reco["country"].isin(sel_countries)].copy()
    if sel_types is not None:
        sub = sub[sub["club_type"].isin(sel_types)]

    if sub.empty:
        st.warning("Aucune salle ne correspond à ces filtres.")
        return

    st.markdown("---")

    # ---- Tableau ----
    st.subheader("Détail des salles recommandées")
    table_cols = [c for c in [
        "country", "gym_id", "club_type", "score_global", "score_attractivite",
        "score_satisfaction", "impact_meteo", "score_risque", "score_campagne",
    ] if c in sub.columns]
    st.dataframe(sub[table_cols].sort_values("score_global", ascending=False),
                 width="stretch", height=320)

    download_row(sub[table_cols], "recommandations_filtrees", with_pdf=True)

    st.markdown("---")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Top 5 salles recommandées")
        top5 = sub.sort_values("score_global", ascending=False).head(5)
        label_col = "gym_id" if "gym_id" in top5.columns else top5.index.astype(str)
        fig = px.bar(top5, x=label_col, y="score_global", color="country",
                     color_discrete_sequence=SEQ_BLUES_GRAYS)
        fig.update_layout(margin=dict(t=10, b=10), yaxis_title="Score global", xaxis_title="")
        st.plotly_chart(fig, width="stretch")

    with col_right:
        st.subheader("Répartition des scores")
        fig = px.histogram(sub, x="score_global", nbins=20,
                            color_discrete_sequence=[COLOR_TITLE])
        fig.update_layout(margin=dict(t=10, b=10), yaxis_title="Nombre de salles", xaxis_title="Score global")
        st.plotly_chart(fig, width="stretch")

    col_left2, col_right2 = st.columns(2)

    with col_left2:
        st.subheader("Risque vs attractivité")
        fig = px.scatter(sub, x="score_attractivite", y="score_risque", color="country",
                          hover_data=["gym_id"] if "gym_id" in sub.columns else None,
                          color_discrete_sequence=SEQ_BLUES_GRAYS)
        fig.update_layout(margin=dict(t=10, b=10), xaxis_title="Score attractivité", yaxis_title="Score risque")
        st.plotly_chart(fig, width="stretch")

    with col_right2:
        st.subheader("ROI vs satisfaction")
        if "avg_roi" in sub.columns and "score_satisfaction" in sub.columns:
            fig = px.scatter(sub, x="score_satisfaction", y="avg_roi", color="country",
                              hover_data=["gym_id"] if "gym_id" in sub.columns else None,
                              color_discrete_sequence=SEQ_BLUES_GRAYS)
            fig.update_layout(margin=dict(t=10, b=10), xaxis_title="Score satisfaction", yaxis_title="ROI moyen")
            st.plotly_chart(fig, width="stretch")
        else:
            st.markdown("Colonnes `avg_roi` / `score_satisfaction` absentes du fichier filtré.")

    st.markdown("---")

    # ---- Recommandations automatiques ----
    st.subheader("Recommandations automatiques")

    c1, c2 = st.columns(2)
    with c1:
        best_campaign = sub.sort_values("score_campagne", ascending=False).iloc[0] if "score_campagne" in sub.columns else None
        if best_campaign is not None:
            insight("📣 Marketing", f"Prioriser les campagnes sur <b>{best_campaign['country']}</b> "
                                     f"(salle {best_campaign.get('gym_id','—')}) — meilleur score de "
                                     f"performance campagne ({best_campaign['score_campagne']:.2f}).")
        if "avg_roi" in sub.columns:
            best_roi_country = sub.groupby("country")["avg_roi"].mean().idxmax()
            insight("💰 Budget", f"Concentrer le budget marketing additionnel sur <b>{best_roi_country}</b>, "
                                  f"qui affiche le meilleur ROI moyen observé sur les salles retenues.")

    with c2:
        if "avg_weather_score" in sub.columns:
            alert_weather = sub[sub["avg_weather_score"] < 0.5]
            if len(alert_weather):
                insight("🌧️ Alerte météo", f"{len(alert_weather)} salle(s) sous conditions météo "
                                            f"défavorables (score météo &lt; 0.5) — déconseillé de promouvoir "
                                            f"ces salles à court terme.")
            else:
                insight("🌧️ Alerte météo", "Aucune salle retenue n'est en condition météo défavorable.")

        if "score_risque" in sub.columns:
            alert_risk = sub[sub["score_risque"] > 0.60]
            if len(alert_risk):
                insight("⚠️ Alerte risque", f"{len(alert_risk)} salle(s) en risque élevé "
                                            f"(score de risque &gt; 0.60) — action préventive recommandée "
                                            f"(churn, concurrence, météo).")
            else:
                insight("⚠️ Alerte risque", "Aucune salle retenue ne dépasse le seuil de risque critique.")


# =============================================================================
# 9. POINT D'ENTRÉE PRINCIPAL
# =============================================================================

def main() -> None:
    inject_css()

    # ---- Sidebar : logo discret + navigation + filtres globaux ----
    st.sidebar.markdown(
        f"""<div style="text-align:center; padding-bottom:6px;">
                <span style="font-size:1.6rem;">🏋️</span><br>
                <span style="color:{COLOR_TITLE}; font-weight:700; letter-spacing:1px;">FITNESS GROUP</span><br>
                <span class="caption-soft">Dashboard Direction</span>
            </div>""",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("---")

    df_gold     = load_dataset("gold", "GOLD DATA")
    df_reco     = load_dataset("reco", "Recommandations")
    df_forecast = load_dataset("forecast", "Prévisions SARIMAX")

    st.sidebar.markdown("---")
    page = st.sidebar.radio(
        "Navigation",
        ["Vue Exécutive", "Qualité des données", "Prévision (Forecast)", "Recommandations"],
    )

    # ---- Filtre global pays (appliqué quand pertinent) ----
    if df_gold is not None and "country" in df_gold.columns:
        st.sidebar.markdown("### Filtre global")
        global_countries = st.sidebar.multiselect(
            "Pays (vue exécutive / qualité)",
            sorted(df_gold["country"].unique()),
            default=sorted(df_gold["country"].unique()),
        )
        df_gold_filtered = df_gold[df_gold["country"].isin(global_countries)]
    else:
        df_gold_filtered = df_gold

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Dernière mise à jour des données : {datetime.now().strftime('%d/%m/%Y')}")

    # ---- Routage des pages ----
    if page == "Vue Exécutive":
        if df_gold_filtered is None:
            st.warning("Fichier `gold_data.csv` manquant. Charge-le via la sidebar pour afficher cette page.")
        else:
            page_executive(df_gold_filtered)

    elif page == "Qualité des données":
        if df_gold_filtered is None:
            st.warning("Fichier `gold_data.csv` manquant. Charge-le via la sidebar pour afficher cette page.")
        else:
            page_quality(df_gold_filtered)

    elif page == "Prévision (Forecast)":
        if df_forecast is None:
            st.warning("Fichier `sarimax_forecast_frequentation.csv` manquant. Charge-le via la sidebar.")
        else:
            page_forecast(df_forecast)

    elif page == "Recommandations":
        if df_reco is None:
            st.warning("Fichier `recommandations.csv` manquant. Charge-le via la sidebar.")
        else:
            page_reco(df_reco)


if __name__ == "__main__":
    main()
