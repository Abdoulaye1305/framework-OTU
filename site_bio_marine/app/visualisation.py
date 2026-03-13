import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import plotly.express as px


def meta_visualization_interface(label: str, df: pd.DataFrame) -> None:
    """Interactive statistics & visualizations for metadata."""
    if not st.checkbox(
        f"📊 Statistiques & Visualisations Métadonnées - {label}",
        key=f"show_meta_vis_{label}"
    ):
        return
    try:
        st.markdown(f"### Statistiques & Visualisations - Métadonnées ({label})")

        # Histogrammes numériques
        with st.expander("Histogramme - Variables numériques", expanded=False):
            num_cols = df.select_dtypes(include='number').columns.tolist()
            if not num_cols:
                raise ValueError
            selected = st.multiselect(
                "Sélectionner attributs numériques",
                num_cols,
                default=num_cols[:1],
                key=f"meta_hist_cols_{label}"
            )
            dim = st.radio(
                "Dimension graphique",
                ["2D", "3D"],
                key=f"meta_hist_dim_{label}",
                horizontal=True
            )
            show_hist = st.checkbox(
                "Afficher Histogramme",
                key=f"meta_hist_show_{label}"
            )
            if show_hist:
                if dim == "2D":
                    fig, ax = plt.subplots(figsize=(10, 6))
                    for col in selected:
                        sns.histplot(df[col].dropna(), bins=30, kde=True, ax=ax, label=col)
                    ax.legend()
                    ax.set_xlabel("Valeur")
                    ax.set_ylabel("Effectif")
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    if len(selected) != 1:
                        raise ValueError
                    vals = df[selected[0]].dropna()
                    hist, edges = np.histogram(vals, bins=30)
                    df_hist = pd.DataFrame({
                        "mid": (edges[:-1] + edges[1:]) / 2,
                        "count": hist
                    })
                    fig = px.scatter_3d(
                        df_hist,
                        x="mid", y="count", z=[0]*len(df_hist),
                        size="count",
                        labels={"mid": selected[0], "count": "Effectif"}
                    )
                    st.plotly_chart(fig)

                # Conversion indices écologiques en classes
        with st.expander(
            "🔄 Conversion indices écologiques → classes",
            expanded=False
        ):
            convert_cols = ["AMBI","ISI","NSI","NQI1"]
            if not all(col in df.columns for col in convert_cols):
                st.info(
                    "⚠️ Aucune des colonnes écologiques (AMBI, ISI, NSI, NQI1) n'est présente."
                )
            else:
                show_convert = st.checkbox(
                    "Convertir en classes écologiques",
                    key=f"meta_ecoclass_checkbox_{label}"
                )
                if show_convert:
                    # calcul des classes
                    df_status = df.copy()[[]]
                    df_status = df.copy()[convert_cols]
                    df_status["AMBI"] = [
                        1 if float(y) < 1.2 else
                        2 if 1.2 <= float(y) < 3.3 else
                        3 if 3.3 <= float(y) < 4.3 else
                        4 if 4.3 <= float(y) < 5.5 else
                        5
                        for y in df["AMBI"]
                    ]
                    df_status["ISI"] = [
                        5 if y < 4.5 else
                        4 if 4.5 <= y < 6.1 else
                        3 if 6.1 <= y < 7.5 else
                        2 if 7.5 <= y < 9.6 else
                        1
                        for y in df["ISI"]
                    ]
                    df_status["NSI"] = [
                        5 if y < 10 else
                        4 if 10 <= y < 15 else
                        3 if 15 <= y < 20 else
                        2 if 20 <= y < 25 else
                        1
                        for y in df["NSI"]
                    ]
                    df_status["NQI1"] = [
                        5 if y < 0.31 else
                        4 if 0.31 <= y < 0.49 else
                        3 if 0.49 <= y < 0.63 else
                        2 if 0.63 <= y < 0.82 else
                        1
                        for y in df["NQI1"]
                    ]
                    # choix d'affichage
                    view_option = st.radio(
                        "Afficher",
                        [
                            "Uniquement classes écologiques",
                            "Toutes les colonnes"
                        ],
                        key=f"meta_ecoclass_view_{label}"
                    )
                    if view_option == "Uniquement classes écologiques":
                        display_df = df_status
                    else:
                        display_df = df.copy()
                        for col in convert_cols:
                            display_df[col] = df_status[col]
                    st.dataframe(display_df)
                    csv = display_df.to_csv(index=True).encode("utf-8")
                    st.download_button(
                        "⬇️ Télécharger CSV",
                        data=csv,
                        file_name=f"classes_ecologiques_{label}.csv",
                        mime="text/csv",
                        key=f"meta_ecoclass_download_{label}"
                    )
        # Distribution - classes écologiques calculées - classes écologiques calculées
        with st.expander("Distribution - Classes écologiques", expanded=False):
            show_dist = st.checkbox(
                "Afficher Distribution",
                key=f"meta_ecoclass_dist_show_{label}"
            )
            if show_dist:
                if 'df_status' not in locals():
                    st.info("ℹ️ Convertissez d'abord les indices en classes écologiques.")
                else:
                    idx = st.selectbox(
                        "Choisir indice écologique",
                        convert_cols,
                        key=f"meta_ecoclass_dist_idx_{label}"
                    )
                    counts = df_status[idx].value_counts().sort_index()
                    fig, ax = plt.subplots(figsize=(8, 6))
                    sns.barplot(
                        x=counts.index.astype(str),
                        y=counts.values,
                        palette='pastel',
                        ax=ax
                    )
                    ax.set_xlabel(idx)
                    ax.set_ylabel("Effectif")
                    plt.xticks(rotation=0)
                    st.pyplot(fig)
                    plt.close(fig)

    except Exception:
        st.error(
            "La fonctionnalité demandée est incompatible avec votre jeu de données."
            " Veuillez vérifier votre sélection."
        )
        st.error(
            "La fonctionnalité demandée est incompatible avec votre jeu de données."
            " Veuillez vérifier votre sélection."
        )

def otu_visualization_interface(label: str, df: pd.DataFrame) -> None:
    """Interactive statistics & visualizations for OTU tables."""
    if not st.checkbox(f"📊 Statatistiques & Visualisations OTU - {label}", key=f"show_otu_vis_{label}"):
        return
    try:
        st.markdown(f"### Statistiques & Visualisations - OTU ({label})")

        # --- 1) Statistiques descriptives
        with st.expander("Résumé Statistiques Descriptives", expanded=False):
            if st.checkbox("Afficher Statistiques Descriptives", key=f"otu_desc_show_{label}"):
                num_df = df.select_dtypes(include='number')
                if num_df.empty:
                    raise ValueError("Pas de colonnes numériques pour les stats.")
                st.dataframe(num_df.describe())

        # --- 2) Histogramme de richesse
        with st.expander("Histogramme - Abondance OTU", expanded=False):
            if st.checkbox("Afficher Histogramme Abondance", key=f"otu_hist_show_{label}"):
                dim = st.radio("Dimension graphique", ["2D", "3D"], key=f"otu_hist_dim_{label}", horizontal=True)
                richness = (df > 0).sum(axis=1)
                if dim == "2D":
                    fig, ax = plt.subplots(figsize=(10, 6))
                    sns.histplot(richness, bins=30, kde=True, ax=ax)
                    ax.set_xlabel("Abondance totale")
                    ax.set_ylabel("Nombre d'échantillons")
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    hist, edges = np.histogram(richness, bins=30)
                    df_hist = pd.DataFrame({
                        "mid": (edges[:-1] + edges[1:]) / 2,
                        "count": hist
                    })
                    fig = px.scatter_3d(
                        df_hist, x="mid", y="count", z=[0]*len(df_hist),
                        size="count", labels={"mid": "Abondance", "count": "Effectif"}
                    )
                    st.plotly_chart(fig)

        # --- 3) PCA
        with st.expander("PCA - Analyse en Composantes Principales", expanded=False):
            if st.checkbox("Afficher PCA", key=f"otu_pca_show_{label}"):
                dim = st.radio("Dimension PCA", ["2D", "3D"], key=f"otu_pca_dim_{label}", horizontal=True)
                # on garde seulement les OTU présentes dans >=5 échantillons
                otu_counts = (df > 0).sum(axis=0)
                filtered = df.loc[:, otu_counts[otu_counts >= 5].index]
                if filtered.shape[1] < 2:
                    raise ValueError("Pas assez de colonnes pour PCA.")
                scaled = StandardScaler().fit_transform(filtered)
                if dim == "2D":
                    pca = PCA(n_components=2)
                    res = pca.fit_transform(scaled)
                    fig, ax = plt.subplots(figsize=(10, 8))
                    sns.scatterplot(x=res[:,0], y=res[:,1], ax=ax)
                    ax.set_xlabel("PC1")
                    ax.set_ylabel("PC2")
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    pca = PCA(n_components=3)
                    res = pca.fit_transform(scaled)
                    df_pca = pd.DataFrame(res, columns=["PC1","PC2","PC3"], index=df.index)
                    df_pca["Sample"] = df_pca.index.astype(str)
                    fig = px.scatter_3d(
                        df_pca, x="PC1", y="PC2", z="PC3", text="Sample"
                    )
                    fig.update_traces(mode='markers+text', textposition='top center')
                    st.plotly_chart(fig)

        # --- 4) SVD ---
        with st.expander("🔢 SVD – Décomposition en valeurs singulières", expanded=False):
            if st.checkbox("Afficher SVD", key=f"otu_svd_show_{label}"):
                # Préparation
                df_num = df.select_dtypes(include='number').fillna(0)
                if df_num.shape[1] < 1:
                    raise ValueError("Pas de colonnes numériques pour SVD.")
                max_comp = min(df_num.shape)
                n_comp = st.slider(
                    "Nombre de composantes",
                    min_value=1, max_value=max_comp,
                    value=min(2, max_comp),
                    key=f"otu_svd_n_{label}"
                )

                # Calcul
                svd = SVD(n_components=n_comp)
                reduced = svd.transform(df_num.values)  # shape=(n_samples,n_comp)
                cols = [f"SV{i+1}" for i in range(n_comp)]
                df_svd = pd.DataFrame(reduced, columns=cols, index=df.index)
                df_svd["Sample"] = df_svd.index.astype(str)

                # Création des colonnes de groupe
                df_svd["GroupPref"] = df_svd["Sample"].str.split("_").str[0]
                df_svd["GroupSuff"] = df_svd["Sample"].str[-1]

                # Choix du mode de couleur
                color_mode = st.selectbox(
                    "Mode de coloration",
                    ["Aucune", "Préfixe", "Suffixe"],
                    key=f"otu_svd_color_mode_{label}"
                )
                color_arg = None
                if color_mode == "Préfixe":
                    color_arg = "GroupPref"
                elif color_mode == "Suffixe":
                    color_arg = "GroupSuff"

                # --- Affichage selon le nombre de composantes ---
                if n_comp == 1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    bars = ax.bar(
                        df_svd["Sample"],
                        df_svd["SV1"],
                        color=None if color_arg is None else
                        df_svd.groupby(color_arg)["SV1"].apply(lambda x: x).index.map(dict(zip(
                            df_svd[color_arg].unique(),
                            px.colors.qualitative.Plotly[:df_svd[color_arg].nunique()]
                        )))
                    )
                    ax.set_xlabel("Sample")
                    ax.set_ylabel("SV1")
                    plt.xticks(rotation=90)
                    st.pyplot(fig)
                    plt.close(fig)

                elif n_comp == 2:
                    # 2D scatter
                    if color_arg is None:
                        fig = px.scatter(
                            df_svd, x="SV1", y="SV2",
                            text="Sample",
                            title=f"SVD 2D – {label}"
                        )
                        fig.update_traces(
                            mode='markers+text',
                            textposition='top center',
                            marker=dict(size=8)
                        )
                    else:
                        fig = px.scatter(
                            df_svd, x="SV1", y="SV2",
                            text="Sample", color=color_arg,
                            title=f"SVD 2D – {label}"
                        )
                        for trace in fig.data:
                            trace.update(
                                mode='markers+text',
                                textposition='top center',
                                marker=dict(size=8),
                                textfont=dict(color=trace.marker.color)
                            )

                    st.plotly_chart(fig)

                else:  # n_comp >= 3
                    # 3D scatter
                    if color_arg is None:
                        fig = px.scatter_3d(
                            df_svd, x="SV1", y="SV2", z="SV3",
                            text="Sample",
                            title=f"SVD 3D – {label}"
                        )
                        fig.update_traces(
                            mode='markers+text',
                            textposition='top center',
                            marker=dict(size=5)
                        )
                    else:
                        fig = px.scatter_3d(
                            df_svd, x="SV1", y="SV2", z="SV3",
                            text="Sample", color=color_arg,
                            title=f"SVD 3D – {label}"
                        )
                        for trace in fig.data:
                            trace.update(
                                mode='markers+text',
                                textposition='top center',
                                marker=dict(size=5),
                                textfont=dict(color=trace.marker.color)
                            )

                    st.plotly_chart(fig)

    except Exception as e:
        st.error(
            "La fonctionnalité demandée est incompatible avec votre jeu de données. "
            "Veuillez vérifier votre sélection."
        )
