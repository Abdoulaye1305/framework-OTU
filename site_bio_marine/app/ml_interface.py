from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io

from app import loader
from app.src_ml import (
    DataPreprocessing,
    SML,
    SVDHandler,
    PCoAHandler,
)


def _get_ml_state() -> dict:
    """Petit helper pour ranger tout ce qui concerne la partie ML dans le session_state."""
    if "ml_state" not in st.session_state:
        st.session_state["ml_state"] = {}
    return st.session_state["ml_state"]


def _show_rf_metrics(metrics: dict) -> None:
    """Affichage stylé des métriques Random Forest."""
    f1 = metrics.get("F1 Score")
    kappa = metrics.get("Kappa Score")
    recalls = metrics.get("Recall Score", [])

    col1, col2 = st.columns(2)
    if f1 is not None:
        with col1:
            st.metric("F1 score (pondéré)", f"{float(f1):.3f}")
    if kappa is not None:
        with col2:
            st.metric("Score de Kappa", f"{float(kappa):.3f}")

    # Tableau rappel par classe
    if isinstance(recalls, (list, tuple)) and len(recalls) > 0:
        df_rec = pd.DataFrame(
            {
                "Classe": [f"Classe {i}" for i in range(len(recalls))],
                "Recall": [round(float(r), 3) for r in recalls],
            }
        )
        st.markdown("**Rappel par classe**")
        st.table(df_rec)


def _section_title(num: int, text: str, emoji: str = "") -> None:
    """Titre de section joli avec badge numéroté, fond bleu pill."""
    st.markdown(
        f"""
        <div style="
            margin-top: 1.5rem;
            margin-bottom: 0.6rem;
            padding: 0.65rem 1.1rem;
            border-radius: 999px;
            background: linear-gradient(135deg,#0ea5e9,#2563eb);
            display: inline-flex;
            align-items: center;
            box-shadow: 0 8px 20px rgba(37,99,235,0.25);
            color: white;
        ">
          <div style="
              width: 28px;
              height: 28px;
              border-radius: 999px;
              background: white;
              color: #2563eb;
              display: flex;
              align-items: center;
              justify-content: center;
              font-weight: 700;
              margin-right: 0.75rem;
              font-size: 14px;
          ">{num}</div>
          <div style="font-size: 1.05rem; font-weight: 600;">
            {emoji} {text}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def _df_to_text_with_index_name(df: pd.DataFrame, fmt: str) -> tuple[str, str, str]:
    """
    Convertit un DataFrame en texte pour téléchargement
    en gardant le nom de l'index dans le fichier exporté.
    Retourne: (contenu, mime, extension)
    """
    df_exp = df.copy()

    # Garantir un nom d'index (sinon pandas met une colonne vide à gauche)
    if df_exp.index.name is None or str(df_exp.index.name).strip() == "":
        df_exp.index.name = "index"

    fmt = fmt.lower()
    if fmt == "csv":
        sep = ","
        mime = "text/csv"
        ext = "csv"
    elif fmt == "tsv":
        sep = "\t"
        mime = "text/tab-separated-values"
        ext = "tsv"
    elif fmt == "txt":
        # txt tabulé pour rester lisible / compatible tableur
        sep = "\t"
        mime = "text/plain"
        ext = "txt"
    else:
        raise ValueError(f"Format non supporté : {fmt}")

    buf = io.StringIO()
    # index=True + index_label=index.name => garde explicitement le nom de l’index
    df_exp.to_csv(buf, sep=sep, index=True, index_label=df_exp.index.name, encoding="utf-8")
    return buf.getvalue(), mime, ext

ML_INDEX_TOKEN = "__INDEX__"

def _has_meaningful_index(df: pd.DataFrame) -> bool:
    """True si le DataFrame porte déjà un index exploitable comme identifiant."""
    return bool(df.index.name) or not isinstance(df.index, pd.RangeIndex)

def _sample_id_options(df: pd.DataFrame) -> list[str]:
    """Liste des options de sélection d'identifiants : colonnes + index éventuel."""
    options = list(df.columns)
    if ML_INDEX_TOKEN not in options:
        options.append(ML_INDEX_TOKEN)
    return options

def _format_sample_option(option: str, df: pd.DataFrame) -> str:
    """Libellé lisible dans l'interface pour l'option d'index."""
    if option != ML_INDEX_TOKEN:
        return option
    idx_name = df.index.name or "(sans nom)"
    return f"[INDEX] Utiliser l'index actuel — {idx_name}"

def _get_sample_ids(df: pd.DataFrame, sample_source: str) -> pd.Series:
    """Renvoie la série d'identifiants depuis une colonne ou depuis l'index."""
    if sample_source == ML_INDEX_TOKEN:
        return pd.Series(df.index.astype(str), index=df.index)
    if sample_source not in df.columns:
        raise KeyError(f"La source d'identifiants {sample_source!r} est introuvable.")
    return df[sample_source].astype(str)


def _safe_filename(name: str) -> str:
    """Nettoyage léger de nom de fichier."""
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name).strip("_") or "export"

def machine_learning_interface(preprocessed_data: dict) -> None:
    """
    Interface complète de l’onglet 🧠 Machine Learning.

    Étapes :
      1) Chargement des données (Méta + OTU)
      2) Prétraitement spécifique ML (optionnel)
      3) Modélisation (supervisé / non supervisé)
      4) Visualisation des résultats de base
    """
    ml_state = _get_ml_state()

    # ------------------------------------------------------------------
    # 1️⃣ Chargement des données
    # ------------------------------------------------------------------
    _section_title(1, "Chargement des données pour le Machine Learning", "📥")

    mode_source = st.radio(
        "Source des données pour le ML :",
        [
            "Utiliser les tables déjà chargées dans l’application",
            "Charger de nouveaux fichiers locaux",
        ],
        key="ml_source_mode",
    )

    if mode_source == "Utiliser les tables déjà chargées dans l’application":
        meta_keys = list(preprocessed_data["meta"].keys()) + list(
            preprocessed_data["meta_traite"].keys()
        )
        otu_keys = list(preprocessed_data["otu"].keys()) + list(
            preprocessed_data["otu_traite"].keys()
        )

        if not meta_keys or not otu_keys:
            st.info(
                "⚠️ Aucune table Méta/OTU disponible. Charge des données dans les onglets précédents "
                "ou utilise les fichiers locaux ci-dessous."
            )
        else:
            ml_meta_key = st.selectbox(
                "Sélectionner une table Méta",
                meta_keys,
                key="ml_meta_choice",
            )
            ml_otu_key = st.selectbox(
                "Sélectionner une table OTU",
                otu_keys,
                key="ml_otu_choice",
            )

            if st.button(
                "📥 Utiliser ces tables pour le ML",
                key="ml_use_loaded",
            ):
                meta_df = preprocessed_data["meta"].get(
                    ml_meta_key,
                    preprocessed_data["meta_traite"].get(ml_meta_key),
                )
                otu_df = preprocessed_data["otu"].get(
                    ml_otu_key,
                    preprocessed_data["otu_traite"].get(ml_otu_key),
                )
                if meta_df is None or otu_df is None:
                    st.error("Impossible de récupérer ces tables. Vérifie les sélections.")
                else:
                    ml_state["meta_raw"] = meta_df
                    ml_state["otu_raw"] = otu_df
                    st.success("Données ML initialisées à partir des tables déjà chargées.")

    else:
        meta_file = st.file_uploader(
            "📄 Charger une nouvelle table Méta (local)",
            type=["csv", "tsv", "txt"],
            key="ml_meta_upload",
        )
        otu_file = st.file_uploader(
            "🧬 Charger une nouvelle table OTU (local)",
            type=["csv", "tsv", "txt"],
            key="ml_otu_upload",
        )

        if st.button(
            "📥 Utiliser ces fichiers pour le ML",
            key="ml_use_uploaded",
        ):
            if meta_file is None or otu_file is None:
                st.error("Veuillez charger à la fois une table Méta et une table OTU.")
            else:
                try:
                    meta_df = loader.read_uploaded_stream(meta_file)
                    otu_df = loader.read_uploaded_stream(otu_file)
                    ml_state["meta_raw"] = meta_df
                    ml_state["otu_raw"] = otu_df
                    st.success("Nouvelles données ML chargées depuis des fichiers locaux.")
                except Exception as e:
                    st.error(f"Erreur de lecture des fichiers : {e}")

    # Aperçu rapide
    if "meta_raw" in ml_state and "otu_raw" in ml_state:
        meta_df = ml_state["meta_raw"]
        otu_df = ml_state["otu_raw"]
        with st.expander("🔍 Aperçu des données sélectionnées pour le ML", expanded=False):
            st.write(f"**Méta (ML)** : {meta_df.shape[0]} lignes × {meta_df.shape[1]} colonnes")
            st.dataframe(meta_df.head())
            st.write(f"**OTU (ML)** : {otu_df.shape[0]} lignes × {otu_df.shape[1]} colonnes")
            st.dataframe(otu_df.head())
    else:
        st.info("ℹ️ Aucune donnée ML active pour l’instant.")
        return

    st.markdown("---")

    # ------------------------------------------------------------------
    # 2️⃣ Prétraitement spécifique ML (optionnel)
    # ------------------------------------------------------------------
    _section_title(2, "Prétraitement spécifique ML (optionnel)", "🧹")

    use_ml_preproc = st.checkbox(
        "Activer le prétraitement ML (filtrage, normalisation TMM/CSS, indices → status)",
        key="ml_use_preproc",
        value=False,
    )

    if use_ml_preproc:
        meta_df_src = ml_state["meta_raw"]
        otu_df_src = ml_state["otu_raw"]

        meta_options = _sample_id_options(meta_df_src)
        otu_options = _sample_id_options(otu_df_src)

        meta_fallback = ML_INDEX_TOKEN if _has_meaningful_index(meta_df_src) else meta_options[0]
        otu_fallback = ML_INDEX_TOKEN if _has_meaningful_index(otu_df_src) else otu_options[0]

        meta_default_col = ml_state.get("meta_sample_col", meta_fallback)
        otu_default_col = ml_state.get("otu_sample_col", otu_fallback)

        if meta_default_col not in meta_options:
            meta_default_col = meta_fallback
        if otu_default_col not in otu_options:
            otu_default_col = otu_fallback

        # ------------------------------------------------------------------
        # 🔑 Choix des identifiants
        # ------------------------------------------------------------------
        enable_ids = st.checkbox(
            "🔑 Activer le choix des identifiants d’échantillons",
            key="ml_enable_ids",
            value=False,
        )

        meta_sample_col = ml_state.get("meta_sample_col", meta_default_col)
        otu_sample_col = ml_state.get("otu_sample_col", otu_default_col)

        if enable_ids:
            meta_sample_col = st.selectbox(
                "Colonne / index de la méta identifiant les échantillons",
                meta_options,
                index=meta_options.index(meta_default_col),
                key="ml_meta_sample_col",
                format_func=lambda opt: _format_sample_option(opt, meta_df_src),
            )

            otu_sample_col = st.selectbox(
                "Colonne / index de la table OTU identifiant les échantillons",
                otu_options,
                index=otu_options.index(otu_default_col),
                key="ml_otu_sample_col",
                format_func=lambda opt: _format_sample_option(opt, otu_df_src),
            )

            if st.button(
                "✅ Appliquer ces identifiants d’échantillons",
                key="ml_apply_ids",
            ):
                ml_state["meta_sample_col"] = meta_sample_col
                ml_state["otu_sample_col"] = otu_sample_col
                st.success("Identifiants d’échantillons appliqués.")
        else:
            st.info(
                "ℹ️ Choix explicite des identifiants désactivé. "
                "Les derniers identifiants appliqués (ou un index déjà défini, sinon les premières colonnes) seront utilisés."
            )

        # valeurs finales pour la suite
        meta_sample_col = ml_state.get("meta_sample_col", meta_sample_col)
        otu_sample_col = ml_state.get("otu_sample_col", otu_sample_col)

        # ------------------------------------------------------------------
        # ⚖️ Équilibrage Méta & OTU
        # ------------------------------------------------------------------
        enable_balance = st.checkbox(
            "⚖️ Activer l’équilibrage Méta & OTU",
            key="ml_enable_balance",
            value=False,
        )

        meta_ids = _get_sample_ids(meta_df_src, meta_sample_col)
        otu_ids = _get_sample_ids(otu_df_src, otu_sample_col)
        common_samples = sorted(set(meta_ids) & set(otu_ids))

        if enable_balance:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Échantillons Méta", int(meta_ids.nunique()))
            with col2:
                st.metric("Échantillons OTU", int(pd.Series(otu_ids).nunique()))
            with col3:
                st.metric("Échantillons communs", len(common_samples))

            if st.button(
                "⚖️ Appliquer l'équilibrage sur les échantillons",
                key="ml_do_balance",
            ):
                if not common_samples:
                    st.error(
                        "Aucun échantillon commun entre la méta et la table OTU "
                        "avec les colonnes sélectionnées."
                    )
                else:
                    meta_eq = meta_df_src[meta_ids.isin(common_samples)].copy()
                    otu_eq = otu_df_src[otu_ids.isin(common_samples)].copy()

                    ml_state["meta_eq"] = meta_eq
                    ml_state["otu_eq"] = otu_eq

                    st.success(
                        "Équilibrage appliqué (Méta & OTU restreints aux échantillons communs)."
                    )

        # On définit les tables à utiliser pour la suite :
        if "meta_eq" in ml_state and "otu_eq" in ml_state:
            meta_for_ml = ml_state["meta_eq"]
            otu_for_ml = ml_state["otu_eq"]
        else:
            meta_for_ml = meta_df_src
            otu_for_ml = otu_df_src

        # Aperçu après équilibrage : seulement si l'équilibrage a été réellement calculé
        if "meta_eq" in ml_state and "otu_eq" in ml_state:
            with st.expander("🔍 Aperçu après équilibrage (si appliqué)", expanded=False):
                st.write(f"**Méta pour ML** : {meta_for_ml.shape}")
                st.dataframe(meta_for_ml.head())
                st.write(f"**OTU pour ML** : {otu_for_ml.shape}")
                st.dataframe(otu_for_ml.head())

        # ------------------------------------------------------------------
        # 🧴 Filtrage & Normalisation
        # ------------------------------------------------------------------
        enable_filter_norm = st.checkbox(
            "🧴 Activer le filtrage & la normalisation",
            key="ml_enable_filter_norm",
            value=False,
        )

        if enable_filter_norm:
            col1, col2 = st.columns(2)
            with col1:
                filter_R = st.number_input(
                    "Seuil de profondeur par échantillon (filter_R)",
                    min_value=0,
                    value=1000,
                    step=100,
                    key="ml_filter_R",
                )
            with col2:
                filter_C = st.number_input(
                    "Seuil d’abondance totale OTU (filter_C)",
                    min_value=0,
                    value=10,
                    step=1,
                    key="ml_filter_C",
                )

            norm_choice = st.selectbox(
                "Normalisation des OTU",
                ["Aucune", "TMM", "CSS"],
                key="ml_norm_choice",
            )

            if st.button("🚀 Lancer le prétraitement ML", key="ml_run_preproc"):
                dp = DataPreprocessing()
                normalize = "" if norm_choice == "Aucune" else norm_choice

                try:
                    otu_filtered_matched, otu_status_normalized = dp.preprocess_data(
                        df_otu=otu_for_ml,
                        df_metadata=meta_for_ml,
                        filter_R=filter_R,
                        filter_C=filter_C,
                        normalize=normalize,
                        meta_sample_col=meta_sample_col,
                        otu_sample_col=otu_sample_col,
                    )
                    ml_state["ml_filtered"] = otu_filtered_matched
                    ml_state["ml_normalized"] = otu_status_normalized
                    st.success("Prétraitement ML terminé.")
                except Exception as e:
                    st.error(f"Erreur pendant le prétraitement ML : {e}")
        else:
            st.info(
                "ℹ️ Filtrage / normalisation désactivés. Tu peux les activer pour appliquer le "
                "prétraitement ML."
            )

        # Aperçus finaux (uniquement si calculés)
        if "ml_filtered" in ml_state:
            with st.expander("🔍 OTU filtrées + méta (ml_filtered)", expanded=False):
                df_f = ml_state["ml_filtered"]
                st.write(f"Shape : {df_f.shape}")
                st.dataframe(df_f.head())

        if "ml_normalized" in ml_state and ml_state["ml_normalized"] is not None:
            with st.expander("🔍 OTU normalisées + status (ml_normalized)", expanded=False):
                df_n = ml_state["ml_normalized"]
                st.write(f"Shape : {df_n.shape}")
                st.dataframe(df_n.head())

    else:
        st.info(
            "ℹ️ Prétraitement ML désactivé. La modélisation utilisera les tables brutes "
            "ou les tables déjà prétraitées si disponibles."
        )

    # ------------------------------------------------------------------
    # 📤 Export des données prétraitées
    # ------------------------------------------------------------------
    st.markdown("### 📤 Export des données (prétraitement)")

    export_candidates: dict[str, pd.DataFrame] = {}

    # priorités logiques côté prétraitement
    if "ml_normalized" in ml_state and isinstance(ml_state.get("ml_normalized"), pd.DataFrame):
        export_candidates["ml_normalized (OTU normalisées + status)"] = ml_state["ml_normalized"]

    if "ml_filtered" in ml_state and isinstance(ml_state.get("ml_filtered"), pd.DataFrame):
        export_candidates["ml_filtered (OTU filtrées + méta)"] = ml_state["ml_filtered"]

    if "meta_eq" in ml_state and isinstance(ml_state.get("meta_eq"), pd.DataFrame):
        export_candidates["meta_eq (métadonnées équilibrées)"] = ml_state["meta_eq"]

    if "otu_eq" in ml_state and isinstance(ml_state.get("otu_eq"), pd.DataFrame):
        export_candidates["otu_eq (OTU équilibrées)"] = ml_state["otu_eq"]

    if not export_candidates:
        st.info(
            "ℹ️ Aucun dataset prétraité/équilibré disponible à exporter pour le moment. "
            "Lance d’abord les étapes de prétraitement."
        )
    else:
        col_exp1, col_exp2 = st.columns([2, 1])

        with col_exp1:
            ds_label = st.selectbox(
                "Jeu de données à exporter :",
                list(export_candidates.keys()),
                key="ml_export_dataset_choice",
            )

        with col_exp2:
            export_fmt = st.selectbox(
                "Format",
                ["csv", "tsv", "txt"],
                key="ml_export_format_choice",
            )

        df_to_export = export_candidates[ds_label]

        # Aperçu index + nom index
        idx_name = df_to_export.index.name if df_to_export.index.name else "(aucun)"
        st.caption(
            f"Index actuel : **{idx_name}** | Shape : {df_to_export.shape[0]} × {df_to_export.shape[1]}"
        )

        # Conversion
        try:
            file_content, mime, ext = _df_to_text_with_index_name(df_to_export, export_fmt)
            base_name = _safe_filename(ds_label.split(" ")[0])  # ex: ml_normalized
            file_name = f"{base_name}_export.{ext}"

            st.download_button(
                label=f"⬇️ Télécharger en .{ext}",
                data=file_content,
                file_name=file_name,
                mime=mime,
                key="ml_download_preprocessed_data",
            )
        except Exception as e:
            st.error(f"Erreur pendant la préparation de l’export : {e}")

    # ------------------------------------------------------------------
    # 3️⃣ Modélisation (Supervisé / Non supervisé)
    # ------------------------------------------------------------------
    _section_title(3, "Modélisation (supervisée / non supervisée)", "🧠")

    enable_modeling = st.checkbox(
        "Activer la modélisation (supervisée / non supervisée)",
        value=False,
        key="ml_enable_modeling",
    )

    if enable_modeling:
        tab_sup, tab_unsup = st.tabs(
            ["📘 Apprentissage supervisé", "📗 Apprentissage non supervisé"]
        )

        # --------------------- Apprentissage supervisé -----------------
        with tab_sup:
            candidates: dict[str, pd.DataFrame] = {}
            if "ml_normalized" in ml_state and ml_state.get("ml_normalized") is not None:
                candidates["OTU normalisées + status (ml_normalized)"] = ml_state[
                    "ml_normalized"
                ]
            if "ml_filtered" in ml_state:
                candidates["OTU filtrées + méta (ml_filtered)"] = ml_state["ml_filtered"]

            if not candidates:
                st.warning(
                    "⚠️ Aucun dataset prétraité disponible. Tu peux soit activer le prétraitement ML, "
                    "soit utiliser directement les données brutes dans une prochaine version."
                )
            else:
                dataset_name = st.selectbox(
                    "Jeu de données pour le ML supervisé :",
                    list(candidates.keys()),
                    key="ml_supervised_dataset",
                )
                df_ml = candidates[dataset_name].copy()

                # Choix de la variable cible
                possible_targets = [
                    c for c in df_ml.columns if c in ["AMBI", "ISI", "NSI", "NQI1"]
                ]
                if not possible_targets:
                    st.error(
                        "Aucune colonne cible évidente trouvée (AMBI, ISI, NSI, NQI1). "
                        "Ajoute ces colonnes ou adapte le code au besoin."
                    )
                else:
                    target_col = st.selectbox(
                        "Variable cible (label) :",
                        possible_targets,
                        key="ml_target_col",
                    )

                    # Sélection des features
                    numeric_candidates = (
                        df_ml.select_dtypes(include="number")
                        .columns.drop(target_col, errors="ignore")
                        .tolist()
                    )

                    st.markdown("### Colonnes de features (X)")

                    feature_mode = st.radio(
                        "Mode de sélection des features :",
                        ["Toutes les OTU numériques", "Sélection manuelle"],
                        key="ml_feature_mode",
                        horizontal=True,
                    )

                    if feature_mode == "Toutes les OTU numériques":
                        feature_cols = numeric_candidates
                    else:
                        with st.expander(
                            f"Sélection manuelle des features ({len(numeric_candidates)} colonnes disponibles)",
                            expanded=False,
                        ):
                            feature_cols = st.multiselect(
                                "Colonnes de features (X) :",
                                numeric_candidates,
                                default=numeric_candidates,
                                key="ml_feature_cols",
                            )

                    st.write(f"✅ **{len(feature_cols)}** features sélectionnées.")

                    if not feature_cols:
                        st.error("Sélectionne au moins une feature.")
                    else:
                        X = df_ml[feature_cols].fillna(0)
                        y = df_ml[target_col]

                        strategy = st.selectbox(
                            "Stratégie ML :",
                            [
                                "Random Forest simple",
                                "SVD + Random Forest",
                                "PCoA + Random Forest",
                            ],
                            key="ml_supervised_strategy",
                        )

                        if st.button(
                            "⚙️ Entraîner le modèle supervisé",
                            key="ml_run_supervised",
                        ):
                            try:
                                if strategy == "Random Forest simple":
                                    sml = SML()
                                    rf_model, metrics = sml.random_forest_MDL(X, y)
                                    ml_state["rf_model"] = rf_model
                                    ml_state["rf_metrics"] = metrics
                                    st.success("Random Forest entraîné.")
                                    _show_rf_metrics(metrics)

                                elif strategy == "SVD + Random Forest":
                                    n_components_list = st.session_state.get(
                                        "ml_svd_n_components_list",
                                        [2, 3, 5, 10],
                                    )
                                    handler = SVDHandler(
                                        n_components_list=n_components_list
                                    )
                                    results_svd = handler.choose_best_n_components(X, y)
                                    ml_state["svd_results"] = results_svd
                                    st.success("SVD + RF évalués par GridSearchCV.")
                                    st.dataframe(results_svd)

                                else:  # "PCoA + Random Forest"
                                    n_components_list = st.session_state.get(
                                        "ml_pcoa_n_components_list",
                                        [2, 3, 5, 10],
                                    )
                                    handler = PCoAHandler(
                                        n_components_list=n_components_list,
                                        metric="cosine",
                                    )
                                    results_pcoa, X_pcoa_global = (
                                        handler.choose_best_n_components(X, y)
                                    )
                                    ml_state["pcoa_results"] = results_pcoa
                                    ml_state["X_pcoa_global"] = X_pcoa_global
                                    st.success("PCoA + RF évalués.")
                                    st.dataframe(results_pcoa)
                            except Exception as e:
                                st.error(f"Erreur pendant l'entraînement du modèle : {e}")

        # ------------------- Apprentissage non supervisé --------------
        with tab_unsup:
            st.info(
                "Analyse non supervisée pour explorer la structure des échantillons "
                "sans variable cible."
            )

            # On utilise de préférence les données filtrées ML si elles existent,
            # sinon les OTU brutes
            df_unsup = ml_state.get("ml_filtered")
            if df_unsup is None:
                df_unsup = ml_state.get("otu_raw")

            if df_unsup is None:
                st.warning("⚠️ Aucune donnée disponible pour l’analyse non supervisée.")
            else:
                X_unsup = df_unsup.select_dtypes(include="number").fillna(0)

                method_unsup = st.selectbox(
                    "Méthode non supervisée :",
                    ["SVD", "PCoA"],
                    key="ml_unsup_method",
                )

                if st.button("Lancer l’analyse non supervisée", key="ml_run_unsup"):
                    try:
                        if method_unsup == "SVD":
                            sml = SML()
                            cum_var = sml.exp_var_svd(X_unsup.values)
                            var_df = pd.DataFrame(
                                {
                                    "n_components": list(range(1, len(cum_var) + 1)),
                                    "cum_var_explained": cum_var,
                                }
                            )
                            ml_state["unsup_svd_var"] = var_df
                            st.success("SVD calculée.")
                            st.dataframe(var_df.head())

                        else:
                            sml = SML()
                            pcoa_res, n90 = sml.exp_var_pcoa(X_unsup)
                            coords = pcoa_res.samples.iloc[:, :2]
                            coords["Sample"] = coords.index.astype(str)
                            ml_state["unsup_pcoa_coords"] = coords
                            ml_state["unsup_pcoa_n90"] = int(n90) + 1
                            st.success(
                                "PCoA calculée. Nombre de dimensions pour ≥90% de variance : "
                                f"{int(n90) + 1}"
                            )
                            st.dataframe(coords.head())
                    except Exception as e:
                        st.error(f"Erreur pendant l’analyse non supervisée : {e}")
    else:
        st.info(
            "ℹ️ Modélisation désactivée. Active-la pour entraîner des modèles "
            "supervisés ou explorer les données en non supervisé."
        )

    st.markdown("---")

    # ------------------------------------------------------------------
    # 4️⃣ Visualisation avancée des résultats (persistante + séparée)
    # ------------------------------------------------------------------
    _section_title(4, "Visualisation des résultats", "📊")

    enable_vis = st.checkbox(
        "Activer la visualisation des résultats",
        value=False,
        key="ml_enable_vis",
    )

    if not enable_vis:
        st.info("ℹ️ Visualisation désactivée pour l’instant.")
        return

    # ---------------------------
    # Helpers internes
    # ---------------------------
    def _available_shapes(state: dict) -> pd.DataFrame:
        rows = []
        keys = [
            "meta_raw",
            "otu_raw",
            "meta_eq",
            "otu_eq",
            "ml_filtered",
            "ml_normalized",
            "svd_results",
            "pcoa_results",
            "unsup_svd_var",
            "unsup_pcoa_coords",
            "X_pcoa_global",
        ]
        for k in keys:
            obj = state.get(k)
            if isinstance(obj, pd.DataFrame):
                rows.append(
                    {"Objet": k, "Lignes": int(obj.shape[0]), "Colonnes": int(obj.shape[1])}
                )

        # fallback robuste : tout dataframe présent dans ml_state
        if not rows:
            for k, obj in state.items():
                if isinstance(obj, pd.DataFrame):
                    rows.append(
                        {"Objet": k, "Lignes": int(obj.shape[0]), "Colonnes": int(obj.shape[1])}
                    )

        return pd.DataFrame(rows)

    def _plot_unsup_svd_variance(var_df: pd.DataFrame) -> None:
        if not {"n_components", "cum_var_explained"}.issubset(var_df.columns):
            st.warning(
                "Format inattendu pour unsup_svd_var. Colonnes attendues : "
                "n_components, cum_var_explained."
            )
            st.dataframe(var_df)
            return

        fig = px.line(
            var_df,
            x="n_components",
            y="cum_var_explained",
            markers=True,
            title="SVD non supervisée — Variance expliquée cumulée",
            labels={
                "n_components": "Nombre de composantes",
                "cum_var_explained": "Variance expliquée cumulée",
            },
        )
        fig.add_hline(y=0.90, line_dash="dash", annotation_text="Seuil 90%")
        st.plotly_chart(fig, use_container_width=True)

    def _plot_unsup_pcoa(coords_df: pd.DataFrame) -> None:
        df = coords_df.copy()
        low_cols = {c.lower(): c for c in df.columns}
        if "pc1" in low_cols and "pc2" in low_cols:
            x_col, y_col = low_cols["pc1"], low_cols["pc2"]
        elif "axis.1" in low_cols and "axis.2" in low_cols:
            x_col, y_col = low_cols["axis.1"], low_cols["axis.2"]
        else:
            num_cols = df.select_dtypes(include="number").columns.tolist()
            if len(num_cols) < 2:
                st.warning("Impossible de tracer la PCoA : moins de 2 colonnes numériques.")
                st.dataframe(df.head())
                return
            x_col, y_col = num_cols[0], num_cols[1]

        hover_col = "Sample" if "Sample" in df.columns else None

        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            hover_name=hover_col,
            title="PCoA non supervisée — Projection 2D",
            labels={x_col: "Axe 1", y_col: "Axe 2"},
        )
        st.plotly_chart(fig, use_container_width=True)

    def _plot_supervised_summary(df_res: pd.DataFrame, title: str) -> None:
        st.dataframe(df_res, use_container_width=True)
        wanted = ["exp var", "Mean F1 Score", "Mean AUC ROC"]
        present = [c for c in wanted if c in df_res.columns]
        if not present:
            st.info("Colonnes de métriques attendues non trouvées.")
            return

        vals = df_res[present].iloc[0].astype(float).reset_index()
        vals.columns = ["Métrique", "Valeur"]

        fig = px.bar(
            vals,
            x="Métrique",
            y="Valeur",
            title=title,
            text="Valeur",
        )
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    def _plot_rf_feature_importance(model, feature_names: list[str]) -> None:
        if model is None or not hasattr(model, "feature_importances_"):
            st.info("Modèle RF indisponible ou sans importances.")
            return

        imp = np.asarray(model.feature_importances_, dtype=float)
        n = min(len(imp), len(feature_names))
        if n == 0:
            st.info("Aucune importance/feature disponible.")
            return

        imp = imp[:n]
        feature_names = feature_names[:n]

        df_imp = pd.DataFrame(
            {"Feature": feature_names, "Importance": imp}
        ).sort_values("Importance", ascending=False)

        top_n_max = min(50, len(df_imp))
        top_n_default = min(20, len(df_imp))
        if top_n_max <= 0:
            st.info("Aucune feature à afficher.")
            return

        top_n = st.slider(
            "Top N features à afficher",
            min_value=1,
            max_value=top_n_max,
            value=top_n_default,
            step=1,
            key="ml_vis_top_n_features",
        )

        df_top = df_imp.head(top_n)
        fig = px.bar(
            df_top,
            x="Feature",
            y="Importance",
            title=f"Random Forest — Top {top_n} importances",
        )
        fig.update_layout(xaxis_tickangle=-60)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_top, use_container_width=True)

    def _init_vis_flags():
        defaults = {
            # neutre/global
            "show_shape": False,

            # supervisé
            "show_rf_metrics": False,
            "show_svd_rf": False,
            "show_pcoa_rf": False,
            "show_rf_imp": False,

            # non supervisé
            "show_unsup_svd": False,
            "show_unsup_pcoa": False,
        }
        if "ml_vis_flags" not in st.session_state:
            st.session_state["ml_vis_flags"] = defaults.copy()
        else:
            for k, v in defaults.items():
                st.session_state["ml_vis_flags"].setdefault(k, v)

    def _set_flag(flag: str, value: bool):
        st.session_state["ml_vis_flags"][flag] = value

    def _panel_header_with_close(title: str, flag_key: str, close_btn_key: str) -> None:
        """
        Header avec bouton ❌.
        Si fermeture : on coupe le flag puis rerun immédiat
        pour enlever le bloc entièrement de l'écran.
        """
        c_left, c_right = st.columns([8, 1], vertical_alignment="center")
        with c_left:
            st.markdown(f"#### {title}")
        with c_right:
            if st.button("❌", key=close_btn_key):
                _set_flag(flag_key, False)
                st.rerun()

    _init_vis_flags()
    vis = st.session_state["ml_vis_flags"]

    # ------------------------------------------------------------------
    # 🔹 Zone neutre (globale) : SHAPE uniquement
    # ------------------------------------------------------------------
    st.markdown("### 📐 Vue globale (neutre)")

    s1, s2 = st.columns([1, 5])
    with s1:
        if st.button("Afficher Shape", key="show_shape_btn"):
            _set_flag("show_shape", True)

    if vis["show_shape"]:
        _panel_header_with_close("📐 Shape (vue globale)", "show_shape", "close_shape_x")
        with st.expander("📐 Shapes des objets disponibles", expanded=True):
            shape_df = _available_shapes(ml_state)
            if shape_df.empty:
                st.warning("Aucun DataFrame disponible pour afficher les shapes.")
            else:
                st.dataframe(shape_df, use_container_width=True)

    st.markdown("---")

    # ------------------------------------------------------------------
    # Tabs séparées : supervisé / non supervisé
    # ------------------------------------------------------------------
    tab_vis_sup, tab_vis_unsup = st.tabs(
        ["📘 Visualisations supervisées", "📗 Visualisations non supervisées"]
    )

    # =========================
    # 📘 Supervisé
    # =========================
    with tab_vis_sup:
        st.markdown("### Commandes supervisées")

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            if st.button("Afficher RF métriques", key="sup_show_rf"):
                _set_flag("show_rf_metrics", True)

        with r2:
            if st.button("Afficher SVD + RF", key="sup_show_svd"):
                _set_flag("show_svd_rf", True)

        with r3:
            if st.button("Afficher PCoA + RF", key="sup_show_pcoa"):
                _set_flag("show_pcoa_rf", True)

        with r4:
            if st.button("Afficher RF importances", key="sup_show_imp"):
                _set_flag("show_rf_imp", True)

        st.markdown("---")

        if vis["show_rf_metrics"]:
            _panel_header_with_close("🌲 Métriques Random Forest", "show_rf_metrics", "close_rf_metrics_x")
            with st.expander("🌲 Métriques Random Forest", expanded=True):
                if "rf_metrics" in ml_state:
                    _show_rf_metrics(ml_state["rf_metrics"])
                else:
                    st.info("Aucune métrique RF trouvée. Lance « Random Forest simple ».")

        if vis["show_svd_rf"]:
            _panel_header_with_close("🧩 Résultats SVD + RF", "show_svd_rf", "close_svd_rf_x")
            with st.expander("🧩 Résultats SVD + RF", expanded=True):
                if "svd_results" in ml_state and isinstance(ml_state["svd_results"], pd.DataFrame):
                    _plot_supervised_summary(
                        ml_state["svd_results"],
                        title="SVD + RF — Résumé des métriques",
                    )
                else:
                    st.info("Aucun résultat SVD + RF trouvé.")

        if vis["show_pcoa_rf"]:
            _panel_header_with_close("🧠 Résultats PCoA + RF", "show_pcoa_rf", "close_pcoa_rf_x")
            with st.expander("🧠 Résultats PCoA + RF", expanded=True):
                if "pcoa_results" in ml_state and isinstance(ml_state["pcoa_results"], pd.DataFrame):
                    _plot_supervised_summary(
                        ml_state["pcoa_results"],
                        title="PCoA + RF — Résumé des métriques",
                    )
                else:
                    st.info("Aucun résultat PCoA + RF trouvé.")

        if vis["show_rf_imp"]:
            _panel_header_with_close("📌 Importance des features RF", "show_rf_imp", "close_rf_imp_x")
            with st.expander("📌 Importance des features RF", expanded=True):
                rf_model = ml_state.get("rf_model")

                # priorité aux features sauvegardées à l'entraînement
                feat_names = ml_state.get("last_feature_cols")

                # fallback si pas dispo
                if not feat_names:
                    df_fallback = ml_state.get("ml_normalized", ml_state.get("ml_filtered"))
                    if isinstance(df_fallback, pd.DataFrame):
                        feat_names = df_fallback.select_dtypes(include="number").columns.tolist()

                if rf_model is None:
                    st.info("Aucun modèle RF en mémoire.")
                elif not feat_names:
                    st.info("Aucune feature disponible.")
                else:
                    _plot_rf_feature_importance(rf_model, feat_names)

    # =========================
    # 📗 Non supervisé
    # =========================
    with tab_vis_unsup:
        st.markdown("### Commandes non supervisées")

        u1, u2 = st.columns(2)
        with u1:
            if st.button("Afficher SVD non sup", key="unsup_show_svd"):
                _set_flag("show_unsup_svd", True)

        with u2:
            if st.button("Afficher PCoA non sup", key="unsup_show_pcoa"):
                _set_flag("show_unsup_pcoa", True)

        st.markdown("---")

        if vis["show_unsup_svd"]:
            _panel_header_with_close("📈 SVD (non supervisé)", "show_unsup_svd", "close_unsup_svd_x")
            with st.expander("📈 SVD (non supervisé)", expanded=True):
                if "unsup_svd_var" in ml_state and isinstance(ml_state["unsup_svd_var"], pd.DataFrame):
                    var_df = ml_state["unsup_svd_var"].copy()

                    if {"n_components", "cum_var_explained"}.issubset(var_df.columns):
                        cands = var_df.loc[var_df["cum_var_explained"] >= 0.90, "n_components"]
                        best_nc = int(cands.min()) if len(cands) > 0 else "Non atteint"
                        exp_at_best = (
                            float(var_df.loc[var_df["n_components"] == best_nc, "cum_var_explained"].iloc[0])
                            if isinstance(best_nc, int)
                            else float(var_df["cum_var_explained"].max())
                        )
                        met = pd.DataFrame(
                            [{
                                "Best NC (>=90%)": best_nc,
                                "exp var @ Best NC": round(exp_at_best, 3),
                                "Max exp var calculée": round(float(var_df["cum_var_explained"].max()), 3),
                                "Nb composantes testées": int(var_df["n_components"].nunique()),
                            }],
                            index=["SVD (non sup)"],
                        )
                        st.dataframe(met, use_container_width=True)

                    _plot_unsup_svd_variance(var_df)
                else:
                    st.info("Aucun résultat SVD non supervisé trouvé.")

        if vis["show_unsup_pcoa"]:
            _panel_header_with_close("🗺️ PCoA (non supervisé)", "show_unsup_pcoa", "close_unsup_pcoa_x")
            with st.expander("🗺️ PCoA (non supervisé)", expanded=True):
                if "unsup_pcoa_coords" in ml_state and isinstance(ml_state["unsup_pcoa_coords"], pd.DataFrame):
                    coords = ml_state["unsup_pcoa_coords"].copy()

                    num_cols = coords.select_dtypes(include="number").columns.tolist()
                    if len(num_cols) >= 2:
                        x_col, y_col = num_cols[0], num_cols[1]
                        var_x = float(coords[x_col].var(ddof=1)) if len(coords) > 1 else 0.0
                        var_y = float(coords[y_col].var(ddof=1)) if len(coords) > 1 else 0.0
                        tot = var_x + var_y if (var_x + var_y) > 0 else 1.0

                        met = pd.DataFrame(
                            [{
                                "Dimensions affichées": 2,
                                "Nb échantillons": int(coords.shape[0]),
                                "Var axe 1 (estimée)": round(var_x / tot, 3),
                                "Var axe 2 (estimée)": round(var_y / tot, 3),
                                "Var cumulée 2 axes (estimée)": round((var_x + var_y) / tot, 3),
                                "Best NC (>=90%)": ml_state.get("unsup_pcoa_n90", "N/A"),
                            }],
                            index=["PCoA (non sup)"],
                        )
                        st.dataframe(met, use_container_width=True)

                    _plot_unsup_pcoa(coords)

                    if "unsup_pcoa_n90" in ml_state:
                        st.caption(
                            f"Dimensions nécessaires pour ≥90% de variance : "
                            f"{ml_state['unsup_pcoa_n90']}"
                        )
                else:
                    st.info("Aucune coordonnée PCoA non supervisée trouvée.")
