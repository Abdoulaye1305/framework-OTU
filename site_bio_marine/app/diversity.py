import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from scipy.spatial.distance import pdist, squareform
from skbio.diversity.alpha import shannon, simpson
from skbio.stats.ordination import pcoa
from umap import UMAP
from pandas.api.types import is_numeric_dtype


def alpha_diversity_interface(otu_data: dict[str, pd.DataFrame]) -> None:
    """Interface α-diversité : calcul VS visualisation."""
    if not st.checkbox("Afficher α-diversité", key="alpha_main"):
        return
    st.markdown("## 🌿 α-diversité")

    # 1) Calcul des indices α
    with st.expander("🧮 Calcul des indices α", expanded=False):
        choices = st.multiselect(
            "Choisissez les indices à calculer",
            ["Shannon-Wiener", "Simpson", "Margalef"],
            default=["Shannon-Wiener"]
        )
        if not choices:
            st.info("Sélectionnez au moins un indice.")
        else:
            results: dict[str, pd.DataFrame] = {}
            for name, df in otu_data.items():
                num_df = df.apply(pd.to_numeric, errors="coerce").fillna(0)
                vals = num_df.values
                res: dict[str, list[float]] = {}
                if "Shannon-Wiener" in choices:
                    res["Shannon-Wiener"] = [shannon(row) for row in vals]
                if "Simpson" in choices:
                    res["Simpson"] = [simpson(row) for row in vals]
                if "Margalef" in choices:
                    res["Margalef"] = [
                        (np.count_nonzero(row) - 1) / np.log(np.sum(row) or 1)
                        for row in vals
                    ]
                results[name] = pd.DataFrame(res, index=num_df.index)

            display = pd.concat(results, axis=1)
            st.dataframe(display)

    # 2) Export (EN DEHORS de l’expander de calcul)
    if display is not None:
        # 2.1 : Préparer une table à plat pour l’export
        export_df = display.copy()
        # Si colonnes en MultiIndex, on les joint avec un séparateur clair
        if isinstance(export_df.columns, pd.MultiIndex):
            export_df.columns = [
                f"{lvl0} — {lvl1}"
                for lvl0, lvl1 in export_df.columns
            ]
        # On donne un nom à l’index pour qu’il ne reste pas vide
        index_name = export_df.index.name or "Sample"
        export_df.index.name = index_name

        with st.expander("💾 Export des indices α", expanded=False):
            fmt = st.radio(
                "Format d’export", ["CSV", "TSV", "TXT"],
                key="alpha_export_fmt", horizontal=True
            )
            if fmt == "CSV":
                content = export_df.to_csv(
                    index=True, index_label=index_name
                ).encode("utf-8")
                mime, ext = "text/csv", "csv"
            elif fmt == "TSV":
                content = export_df.to_csv(
                    sep="\t", index=True,
                    index_label=index_name
                ).encode("utf-8")
                mime, ext = "text/tab-separated-values", "tsv"
            else:
                content = export_df.to_csv(
                    sep="\t", index=True,
                    index_label=index_name
                ).encode("utf-8")
                mime, ext = "text/plain", "txt"

            st.download_button(
                label=f"⬇️ Télécharger indices α ({ext.upper()})",
                data=content,
                file_name=f"indices_alpha.{ext}",
                mime=mime,
                key="alpha_export_btn"
            )

    # 2) Visualisation α
    with st.expander("📊 Visualisation α (boîtes à moustaches)", expanded=False):
        if not locals().get("results"):
            st.info("Calculez d’abord vos indices dans l’onglet ci-dessus.")
        else:
            # Concaténer tous les résultats en ajoutant la colonne "Source"
            plot_df = (
                pd.concat(results, names=["Source", "Sample"])
                  .reset_index()
            )

            # Pour chaque indice, tracer un boxplot Seaborn comme dans l'exemple
            for idx in next(iter(results.values())).columns:
                # figure matplotlib
                fig, ax = plt.subplots(figsize=(12, 8))
            
                # boxplot Seaborn côte-à-côte, hue identique à x pour palette pastel
                sns.boxplot(
                    data=plot_df,
                    x="Source",
                    y=idx,
                    hue="Source",
                    dodge=False,
                    palette="pastel",
                    legend=False,
                )

                # suppression de la légende si elle existe
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()

                st.pyplot(fig)

def alpha_network_interface(preprocessed_data: dict[str, dict[str, pd.DataFrame]]) -> None:
    """4e partie : Visualisation réseau α à partir d’une méta + d’un fichier d’indices α."""
    st.subheader("💠 Visualisation Réseau α")

    # --- 1) Choix / import de la méta ---
    all_meta = {**preprocessed_data["meta"], **preprocessed_data["meta_traite"]}
    meta_choice = st.selectbox(
        "Sélectionnez une table Méta ou importez-en une nouvelle",
        list(all_meta.keys()) + ["Importer un fichier Méta"],
        key="net_meta_choice"
    )
    if meta_choice == "Importer un fichier Méta":
        uploaded_meta = st.file_uploader(
            "Charger un fichier Méta (CSV/TSV/TXT)",
            type=["csv", "tsv", "txt"],
            key="net_meta_upload"
        )
        if not uploaded_meta:
            st.info("ℹ️ Importez un fichier Méta pour continuer.")
            return
        sep = "," if uploaded_meta.name.endswith(".csv") else "\t"
        df_meta = pd.read_csv(uploaded_meta, sep=sep)
    else:
        df_meta = all_meta[meta_choice].copy()

    # Choix de la colonne identifiant l’échantillon dans la méta
    sample_col_meta = st.selectbox(
        "Colonne identifiant l’échantillon (Méta)",
        df_meta.columns,
        key="net_meta_sample"
    )
    df_meta = df_meta.set_index(sample_col_meta)

    # --- 2) Chargement du fichier d’indices α ---
    uploaded_idx = st.file_uploader(
        "Charger un fichier d’indices α (CSV/TSV/TXT)",
        type=["csv", "tsv", "txt"],
        key="net_idx_upload"
    )
    if not uploaded_idx:
        st.info("ℹ️ Importez un fichier d’indices α pour continuer.")
        return
    sep_idx = "," if uploaded_idx.name.endswith(".csv") else "\t"
    df_idx = pd.read_csv(uploaded_idx, sep=sep_idx)

    # Choix de la colonne identifiant l’échantillon dans les indices
    sample_col_idx = st.selectbox(
        "Colonne identifiant l’échantillon (Indices α)",
        df_idx.columns,
        key="net_idx_sample"
    )
    df_idx = df_idx.set_index(sample_col_idx)

    # --- 3) Sélection de la colonne d’indice α ---
    numeric_idx_cols = [c for c in df_idx.columns if is_numeric_dtype(df_idx[c])]
    if not numeric_idx_cols:
        st.error("❌ Votre fichier d’indices ne contient aucune colonne numérique.")
        return
    idx_col = st.selectbox(
        "Indice α à utiliser (colonne numérique)",
        numeric_idx_cols,
        key="net_idx_choice"
    )

    # --- 4) Sélection de la colonne de distance dans la méta ---
    numeric_meta_cols = [c for c in df_meta.columns if is_numeric_dtype(df_meta[c])]
    if not numeric_meta_cols:
        st.error("❌ Votre table Méta ne contient aucune colonne numérique pour la distance.")
        return
    dist_col = st.selectbox(
        "Colonne de distance à la cage (colonne numérique dans Méta)",
        numeric_meta_cols,
        key="net_dist_choice"
    )

    # --- 5) Construction et tracé du graphe réseau ---
    G = nx.Graph()
    G.add_node("cage", pos=(0, 0))

    for sample in df_meta.index:
        if sample not in df_idx.index:
            # Si pas d’indice pour cet échantillon, on skip
            continue
        dist = df_meta.loc[sample, dist_col]
        val  = df_idx.loc[sample, idx_col]

        angle = np.random.uniform(0, 2 * np.pi)
        x_pos = dist * np.cos(angle)
        y_pos = dist * np.sin(angle)

        G.add_node(
            sample,
            pos=(x_pos, y_pos),
            alpha_value=val
        )
        G.add_edge("cage", sample)

    pos = nx.get_node_attributes(G, "pos")

    # Normalisation des couleurs selon l’indice α
    node_colors = [
        G.nodes[n].get("alpha_value", 0.5) for n in G.nodes if n != "cage"
    ]
    if node_colors:
        mn, mx = min(node_colors), max(node_colors)
        norm_colors = [
            (G.nodes[n].get("alpha_value", 0.5) - mn) / (mx - mn) if n!="cage" else 0.5
            for n in G.nodes
        ]
    else:
        norm_colors = [0.5 for _ in G.nodes]

    fig, ax = plt.subplots(figsize=(10, 10))
    nx.draw(
        G,
        pos,
        node_color=norm_colors,
        cmap=plt.cm.viridis,
        node_size=400,
        edge_color="skyblue",
        with_labels=False,
        ax=ax
    )
    ax.set_title(
        f"Réseau α – {idx_col} vs {dist_col}",
        fontsize=14
    )
    st.pyplot(fig)

    # --- 6) Nouveauté : exploitation des colonnes non numériques de la méta ---
    cat_cols = [c for c in df_meta.columns if not is_numeric_dtype(df_meta[c])]
    if cat_cols:
        cat_choice = st.selectbox(
            "Sélectionnez une colonne catégorielle (non numérique) pour décliner des graphes",
            ["Aucune"] + cat_cols,
            key="net_cat_choice"
        )
        if cat_choice and cat_choice != "Aucune":
            for category in df_meta[cat_choice].unique():
                samples = df_meta[df_meta[cat_choice] == category].index
                # construire un graphe pour ce sous-ensemble
                Gc = nx.Graph()
                Gc.add_node("cage", pos=(0, 0))
                for s in samples:
                    if s not in df_idx.index:
                        continue
                    d = df_meta.loc[s, dist_col]
                    v = df_idx.loc[s, idx_col]
                    ang = np.random.uniform(0, 2 * np.pi)
                    xp, yp = d * np.cos(ang), d * np.sin(ang)
                    Gc.add_node(s, pos=(xp, yp), alpha_value=v)
                    Gc.add_edge("cage", s)
                posc = nx.get_node_attributes(Gc, "pos")
                vals = [Gc.nodes[n].get("alpha_value",0.5) for n in Gc.nodes]
                if vals:
                    mnc, mxc = min(vals), max(vals)
                    cmapc = [ (Gc.nodes[n].get("alpha_value",0.5)-mnc)/(mxc-mnc) if n!="cage" else 0.5 for n in Gc.nodes ]
                else:
                    cmapc = [0.5]*len(Gc.nodes)
                fig2, ax2 = plt.subplots(figsize=(8, 8))
                nx.draw(Gc, posc,
                        node_color=cmapc,
                        cmap=plt.cm.viridis,
                        node_size=300,
                        edge_color="gray",
                        with_labels=True,
                        ax=ax2)
                ax2.set_title(f"Réseau α – {idx_col} vs {dist_col} | {cat_choice} = {category}")
                st.pyplot(fig2)

    # --- 7) Exploration automatique d'autres colonnes numériques de la Méta ---
    # On récupère toutes les colonnes numériques sauf celle déjà sélectionnée pour la distance
    other_num_cols = [
        c for c in df_meta.columns
        if is_numeric_dtype(df_meta[c]) and c != dist_col
    ]
    if other_num_cols:
        st.markdown("### 🔎 Explorer d'autres colonnes numériques")
        num_choice = st.selectbox(
            "Choisissez une colonne numérique à explorer",
            ["Aucune"] + other_num_cols,
            key="net_num_choice"
        )
        if num_choice and num_choice != "Aucune":
            graph_type = st.selectbox(
                "Type de graphe à afficher",
                [
                    "1️⃣ Couleurs par quartiles",
                    "2️⃣ Séparé par localisation",
                    "3️⃣ Tailles selon indice α"
                ],
                key="net_graph_type"
            )

            # Préparer les valeurs de la colonne choisie
            series = df_meta[num_choice]

            # 1) Couleurs par quartiles
            if graph_type.startswith("1"):
                # on crée 5 bins par quartile
                bins = list(series.quantile([0, 0.25, 0.5, 0.75, 1.0]))
                colors = ["blue", "green", "yellow", "orange", "red"]

                G1 = nx.Graph()
                G1.add_node("cage", pos=(0, 0))
                for s in df_meta.index:
                    if s not in df_idx.index: continue
                    d = df_meta.loc[s, dist_col]
                    v = df_meta.loc[s, num_choice]
                    ang = np.random.uniform(0, 2*np.pi)
                    x, y = d*np.cos(ang), d*np.sin(ang)
                    G1.add_node(s, pos=(x, y), value=v)
                    G1.add_edge("cage", s)

                pos1 = nx.get_node_attributes(G1, "pos")
                def color_bin(val):
                    for i in range(len(bins)-1):
                        if bins[i] <= val < bins[i+1]:
                            return colors[i]
                    return colors[-1]
                node_colors = [
                    color_bin(G1.nodes[n]["value"]) if n!="cage" else "gray"
                    for n in G1.nodes
                ]

                fig1, ax1 = plt.subplots(figsize=(8, 8))
                nx.draw(
                    G1, pos1,
                    node_color=node_colors,
                    with_labels=False,
                    node_size=400,
                    edge_color="skyblue",
                    ax=ax1
                )
                ax1.set_title(f"{num_choice} – couleurs par quartiles")
                st.pyplot(fig1)

            # 2) Séparé par localisation (extrait le 4ᵉ caractère de l’index pour la « station »)
            elif graph_type.startswith("2"):
                for loc in sorted({s[3] for s in df_meta.index}):
                    G2 = nx.Graph()
                    G2.add_node("cage", pos=(0, 0))
                    samples = [s for s in df_meta.index if s[3] == loc]
                    for s in samples:
                        if s not in df_idx.index: continue
                        d = df_meta.loc[s, dist_col]
                        v = df_meta.loc[s, num_choice]
                        ang = np.random.uniform(0, 2*np.pi)
                        x, y = d*np.cos(ang), d*np.sin(ang)
                        G2.add_node(s, pos=(x, y), value=v)
                        G2.add_edge("cage", s)

                    pos2 = nx.get_node_attributes(G2, "pos")
                    vals = [G2.nodes[n]["value"] for n in G2.nodes if n!="cage"]
                    mn, mx = min(vals), max(vals) if vals else (0,1)
                    norm_colors = [
                        (G2.nodes[n].get("value",0.5)-mn)/(mx-mn) if n!="cage" else 0.5
                        for n in G2.nodes
                    ]

                    fig2, ax2 = plt.subplots(figsize=(8, 8))
                    nx.draw(
                        G2, pos2,
                        node_color=norm_colors,
                        cmap=plt.cm.viridis,
                        node_size=300,
                        edge_color="gray",
                        with_labels=True,
                        ax=ax2
                    )
                    ax2.set_title(f"{num_choice} – localisation {loc}")
                    st.pyplot(fig2)

            # 3) Tailles selon l’indice α
            else:
                G3 = nx.Graph()
                G3.add_node("cage", pos=(0, 0))
                # échelle de taille sur l'indice choisi précédemment (idx_col)
                mn_a, mx_a = df_idx[idx_col].min(), df_idx[idx_col].max()
                for s in df_meta.index:
                    if s not in df_idx.index: continue
                    d = df_meta.loc[s, dist_col]
                    a_val = df_idx.loc[s, idx_col]
                    ang = np.random.uniform(0, 2*np.pi)
                    x, y = d*np.cos(ang), d*np.sin(ang)
                    size = 300 + 700 * (a_val - mn_a) / (mx_a - mn_a if mx_a>mn_a else 1)
                    G3.add_node(s, pos=(x, y), value=a_val, size=size)
                    G3.add_edge("cage", s)

                pos3 = nx.get_node_attributes(G3, "pos")
                node_sizes = [G3.nodes[n]["size"] if n!="cage" else 1000 for n in G3.nodes]
                vals3 = [G3.nodes[n]["value"] for n in G3.nodes if n!="cage"]
                mn3, mx3 = min(vals3), max(vals3) if vals3 else (0,1)
                norm3 = [
                    (G3.nodes[n].get("value",0.5)-mn3)/(mx3-mn3)
                    if n!="cage" else 0.5
                    for n in G3.nodes
                ]

                fig3, ax3 = plt.subplots(figsize=(8, 8))
                nx.draw(
                    G3, pos3,
                    node_color=norm3,
                    cmap=plt.cm.viridis,
                    node_size=node_sizes,
                    edge_color="gray",
                    with_labels=True,
                    ax=ax3
                )
                ax3.set_title(f"Tailles selon {idx_col}")
                st.pyplot(fig3)

def beta_network_interface(preprocessed_data: dict[str, dict[str, pd.DataFrame]]) -> None:
    """4e partie complémentaire : Visualisation réseau β à partir d’une méta + matrice β."""
    st.subheader("🌐 Visualisation Réseau β")

    # 1) Choix / import de la méta
    all_meta = {**preprocessed_data["meta"], **preprocessed_data["meta_traite"]}
    meta_choice = st.selectbox(
        "Sélectionnez une table Méta ou importez-en une nouvelle",
        list(all_meta.keys()) + ["Importer un fichier Méta"],
        key="beta_net_meta_choice"
    )
    if meta_choice == "Importer un fichier Méta":
        uploaded_meta = st.file_uploader(
            "Charger un fichier Méta (CSV/TSV/TXT)",
            type=["csv", "tsv", "txt"],
            key="beta_net_meta_upload"
        )
        if not uploaded_meta:
            st.info("ℹ️ Importez un fichier Méta pour continuer.")
            return
        sep = "," if uploaded_meta.name.endswith(".csv") else "\t"
        df_meta = pd.read_csv(uploaded_meta, sep=sep)
    else:
        df_meta = all_meta[meta_choice].copy()

    sample_col_meta = st.selectbox(
        "Colonne identifiant l’échantillon (Méta)",
        df_meta.columns,
        key="beta_net_meta_sample"
    )
    df_meta = df_meta.set_index(sample_col_meta)

    # 2) Import de la matrice β (distance)
    uploaded_beta = st.file_uploader(
        "Charger la matrice β (square DataFrame CSV/TSV/TXT)",
        type=["csv", "tsv", "txt"],
        key="beta_net_matrix"
    )
    if not uploaded_beta:
        st.info("ℹ️ Importez la matrice de distances β pour continuer.")
        return
    sep_b = "," if uploaded_beta.name.endswith(".csv") else "\t"
    data_b = pd.read_csv(uploaded_beta, sep=sep_b, index_col=0)

    # ——— NOUVEAU bloc de compatibilité —————————————————————
    try:
        # 1) vérifier que c'est une matrice carrée
        arr = data_b.values
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("La matrice n'est pas carrée")
        # 2) forcer tout en float pour valider la conversion
        _ = arr.astype(float)
    except Exception as e:
        st.error(
            "❌ Vos données ne sont pas compatibles pour la visualisation réseau β. "
            "Vérifiez que vous avez importé une matrice carrée **et** entièrement numérique."
        )
        st.code(f"Error: {type(e).__name__}: {e}")
        return
    # ————————————————————————————————————————————————

    # 3) Choix de la colonne pour colorer les nœuds (numérique)
    numeric_meta_cols = [c for c in df_meta.columns if is_numeric_dtype(df_meta[c])]
    if not numeric_meta_cols:
        st.error("❌ Votre table Méta ne contient aucune colonne numérique pour la coloration.")
        return
    color_col = st.selectbox(
        "Colonne pour colorer les nœuds (Méta)",
        numeric_meta_cols,
        key="beta_net_color"
    )

    # 4) Slider pour le seuil d’arête
    threshold = st.slider(
        "Seuil d’ajout d’arête (distance β < seuil)",
        min_value=float(data_b.values.min()),
        max_value=float(data_b.values.max()),
        value=0.73,
        step=0.01,
        key="beta_net_threshold"
    )

    # 5) Construction & tracé du graphe numérique
    G = nx.Graph()
    for sample in df_meta.index:
        G.add_node(sample, **df_meta.loc[sample].to_dict())
    samples = list(data_b.index)
    for i, s1 in enumerate(samples):
        for j, s2 in enumerate(samples[i+1:], start=i+1):
            if float(data_b.iloc[i, j]) < threshold:
                G.add_edge(s1, s2, weight=float(data_b.iloc[i, j]))

    # coloration continue
    def get_color(val):
        mn, mx = df_meta[color_col].min(), df_meta[color_col].max()
        norm = (val - mn) / (mx - mn) if mx > mn else 0.5
        return plt.cm.viridis(norm)

    node_colors = [get_color(df_meta.loc[n, color_col]) for n in G.nodes]

    fig, ax = plt.subplots(figsize=(10, 10))
    pos = nx.spring_layout(G, k=0.1, iterations=200)
    nx.draw(
        G, pos,
        node_color=node_colors,
        edge_color='lightgray',
        with_labels=True,
        node_size=400,
        ax=ax
    )
    ax.set_title(f"Réseau β – couleur par « {color_col} », seuil {threshold:.2f}")
    st.pyplot(fig)

    # 6) — Variable catégorielle ————————————————————————
    st.markdown("---")
    st.subheader("📊 Réseau β – Variable catégorielle")

    cat_cols = [c for c in df_meta.columns if not is_numeric_dtype(df_meta[c])]
    if not cat_cols:
        st.info("⚠️ Aucune colonne catégorielle (non numérique) détectée.")
        return

    cat_col = st.selectbox(
        "Choisissez une variable catégorielle pour la coloration",
        cat_cols,
        key="beta_net_cat_choice"
    )

    Gc = nx.Graph()
    for sample in df_meta.index:
        Gc.add_node(sample, category=str(df_meta.loc[sample, cat_col]))
    for i, s1 in enumerate(samples):
        for j, s2 in enumerate(samples[i+1:], start=i+1):
            if float(data_b.iloc[i, j]) < threshold:
                Gc.add_edge(s1, s2)

    posc = nx.spring_layout(Gc, k=0.1, iterations=200)
    categories = sorted({attrs["category"] for _, attrs in Gc.nodes(data=True)})
    cmap = plt.cm.get_cmap("tab10", len(categories))
    color_map = {cat: cmap(i) for i, cat in enumerate(categories)}
    node_colors_cat = [color_map[Gc.nodes[n]["category"]] for n in Gc.nodes]

    fig2, ax2 = plt.subplots(figsize=(10, 10))
    nx.draw(
        Gc,
        posc,
        node_color=node_colors_cat,
        with_labels=True,
        node_size=400,
        edge_color='lightgray',
        ax=ax2
    )
    for cat, col in color_map.items():
        ax2.scatter([], [], c=[col], label=cat, s=100)
    ax2.legend(title=cat_col, bbox_to_anchor=(1.05, 1), loc="upper left")
    ax2.set_title(f"Réseau β – catégorie « {cat_col} » (seuil {threshold:.2f})")
    st.pyplot(fig2)

def beta_diversity_interface(otu_data: dict[str, pd.DataFrame]) -> None:
    """Interface β-diversité : normalisation, calcul et visualisation (PCoA + UMAP)."""
    if not st.checkbox("Afficher β-diversité", key="beta_main"):
        return
    st.markdown("## 🌐 β-diversité")

    # -- Normalisation (avec prise en compte du premier import) --
    with st.expander("⚙️ Normalisation des OTU", expanded=False):
        normalize = st.checkbox(
            "Utiliser l'abondance relative (chaque échantillon somme à 1)",
            key="beta_normalize"
        )
        norm_data: dict[str, pd.DataFrame] = {}
        for name, df in otu_data.items():
            tmp = df.copy()

            # 🚀 Si l'index est le RangeIndex par défaut, on passe la première colonne en index
            if isinstance(tmp.index, pd.RangeIndex) and tmp.index.name is None:
                first_col = tmp.columns[0]
                tmp = tmp.set_index(first_col)

            if normalize:
                norm_data[name] = tmp.div(tmp.sum(axis=1).replace(0, 1), axis=0)
            else:
                norm_data[name] = tmp

        # Aperçu
        for name, df_norm in norm_data.items():
            st.write(f"**Aperçu de « {name} » {'normalisé' if normalize else 'brut'} :**")
            st.dataframe(df_norm.head())

    # -- Calcul des distances (modifié pour intercepter les matrices non numériques) --
    with st.expander("🧮 Calcul des distances β", expanded=False):
        metric = st.selectbox(
            "Choisissez l'indice de distance",
            ["braycurtis", "jaccard", "whittaker"],
            index=0
        )
        metric_fn = "jaccard" if metric == "whittaker" else metric

        mats: dict[str, pd.DataFrame] = {}
        for name, df in norm_data.items():
            try:
                arr  = df.values
                dist = pdist(arr, metric=metric_fn)
                mat  = pd.DataFrame(
                    squareform(dist),
                    index=df.index, columns=df.index
                )
                mats[name] = mat
            except Exception:
                st.error(
                    "❌ Impossible de calculer la matrice de distances β : "
                    "vos données ne sont pas entièrement numériques ou contiennent des valeurs incompatibles."
                )
                return

            st.write(f"**{name}** — matrice {metric}")
            try:
                st.dataframe(mat)
            except ValueError as e:
                if "Duplicate column names" in str(e):
                    st.error(
                        "⚠️ Impossible d’afficher cette matrice : les échantillons "
                        "portent des noms dupliqués. "
                        "Veillez à renommer ou dédupliquer vos index avant de recalculer."
                    )
                else:
                    raise

            # ➡️ Export de cette matrice
            fmt = st.radio(
                f"Format export – {name}",
                ["CSV", "TSV", "TXT"],
                key=f"beta_export_fmt_{name}",
                horizontal=True
            )
            if fmt == "CSV":
                content = mat.to_csv(index=True).encode("utf-8"); mime, ext = "text/csv", "csv"
            elif fmt == "TSV":
                content = mat.to_csv(sep="\t", index=True).encode("utf-8"); mime, ext = "text/tab-separated-values", "tsv"
            else:
                content = mat.to_csv(sep="\t", index=True).encode("utf-8"); mime, ext = "text/plain", "txt"

            st.download_button(
                label=f"⬇️ Télécharger {name} ({ext.upper()})",
                data=content,
                file_name=f"distance_{name}.{ext}",
                mime=mime,
                key=f"beta_export_btn_{name}"
            )

    # -- Ordination PCoA --
    with st.expander("📊 Visualisation β (ordination PCoA)", expanded=False):
        method = st.radio(
            "Type d'ordination",
            ["2D PCoA", "3D PCoA"],
            index=0,
            key="pcoa_ord_method"
        )

        for name, mat in mats.items():
            try:
                pcoa_res = pcoa(mat)
                n_dims = 2 if method == "2D PCoA" else 3
                coords = pcoa_res.samples.iloc[:, :n_dims].copy()
                coords["Sample"] = coords.index.astype(str)
                coords = coords.rename(
                    columns={coords.columns[i]: f"Dim{i+1}" for i in range(n_dims)}
                )

                mode = st.radio(
                    f"Mode d’affichage – PCoA – {name}",
                    ["Standard", "Suffixe (dernier caractère)", "Préfixe (avant _)"],
                    index=0,
                    key=f"pcoa_display_mode_{name}"
                )
                coords["Suffix"] = coords["Sample"].str[-1]
                coords["Prefix"] = coords["Sample"].str.split("_").str[0]

                # on ne passe aucun arg color/series en mode Standard
                if mode == "Standard":
                    color_args = {}
                elif mode == "Suffixe (dernier caractère)":
                    color_args = {"color": "Suffix"}
                else:
                    color_args = {"color": "Prefix"}

                if n_dims == 2:
                    fig = px.scatter(
                        coords,
                        x="Dim1", y="Dim2",
                        text="Sample",
                        title=f"PCoA 2D – {name}",
                        **color_args,
                    )
                else:
                    fig = px.scatter_3d(
                        coords,
                        x="Dim1", y="Dim2", z="Dim3",
                        text="Sample",
                        title=f"PCoA 3D – {name}",
                        **color_args,
                    )

                fig.update_traces(
                    mode="markers+text",
                    textposition="top center",
                    marker=dict(size=6),
                )
                # seulement en mode coloré, on adapte la couleur du texte
                if mode != "Standard":
                    for trace in fig.data:
                        trace.textfont = dict(color=trace.marker.color)

                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Impossible d’ordonner {name} : {e}")

    # -- Visualisation UMAP --
    with st.expander("🗺️ Visualisation β (UMAP)", expanded=False):
        umap_dim = st.radio(
            "UMAP en",
            ["2D", "3D"],
            index=0,
            key="umap_ord_method"
        )

        for name, mat in mats.items():
            st.markdown(f"**UMAP – {name}**")
            try:
                model = UMAP(n_components=2 if umap_dim == "2D" else 3)
                coords_arr = model.fit_transform(mat.values)
                cols = ["Dim1", "Dim2"] + (["Dim3"] if umap_dim == "3D" else [])
                df_coords = pd.DataFrame(coords_arr, index=mat.index, columns=cols)
                df_coords["Sample"] = df_coords.index.astype(str)

                mode = st.radio(
                    f"Mode d’affichage – UMAP – {name}",
                    ["Standard", "Suffixe (dernier caractère)", "Préfixe (avant _)"],
                    index=0,
                    key=f"umap_display_mode_{name}"
                )
                df_coords["Suffix"] = df_coords["Sample"].str[-1]
                df_coords["Prefix"] = df_coords["Sample"].str.split("_").str[0]

                if mode == "Standard":
                    color_args = {}
                elif mode == "Suffixe (dernier caractère)":
                    color_args = {"color": "Suffix"}
                else:
                    color_args = {"color": "Prefix"}

                if umap_dim == "2D":
                    fig = px.scatter(
                        df_coords,
                        x="Dim1", y="Dim2",
                        text="Sample",
                        title=f"UMAP 2D – {name}",
                        **color_args,
                    )
                else:
                    fig = px.scatter_3d(
                        df_coords,
                        x="Dim1", y="Dim2", z="Dim3",
                        text="Sample",
                        title=f"UMAP 3D – {name}",
                        **color_args,
                    )

                fig.update_traces(
                    mode="markers+text",
                    textposition="top center",
                    marker=dict(size=6),
                )
                if mode != "Standard":
                    for trace in fig.data:
                        trace.textfont = dict(color=trace.marker.color)

                st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Impossible de faire UMAP sur {name} : {e}")


    # -- Visualisation β (heatmap) “UMAP 2” --
    with st.expander("📊 Visualisation β (Heatmap)", expanded=False):
        for name, mat in mats.items():
            st.markdown(f"**Heatmap – distance `{metric}` – {name}**")
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(
                mat,
                cmap="YlGnBu",
                square=True,
                cbar=True,
                xticklabels=True,
                yticklabels=True,
                ax=ax
            )
            ax.set_xlabel("Échantillons")
            ax.set_ylabel("Échantillons")
            st.pyplot(fig)
            

# # ------------------------------------------------------------
# # AJOUTS : SVD + calcul indices α + interface α (réduction)
# # ------------------------------------------------------------
# class SVD(BaseEstimator, TransformerMixin):
#     """Transformer SVD pour réduction de dimension (léger et robuste)."""
#     def __init__(self, n_components: int):
#         self.n_components = n_components
#     def fit(self, X, y=None):
#         return self
#     def transform(self, X):
#         U, S, Vt = np.linalg.svd(X, full_matrices=False)
#         return U[:, :self.n_components] * S[:self.n_components]


# def diversity_index_calcul(dataset: pd.DataFrame) -> pd.DataFrame:
#     """Calcule les indices α pour chaque échantillon."""
#     div = pd.DataFrame(index=dataset.index)
#     div['Species_Richness'] = dataset.apply(lambda x: sobs(x.values), axis=1)
#     div['Shannon_Index']    = dataset.apply(lambda x: shannon(x.values), axis=1)
#     div['Simpson_Index']    = dataset.apply(lambda x: simpson(x.values), axis=1)
#     div['Margalef_Index']   = dataset.apply(lambda x: margalef(x.values), axis=1)
#     return div


# def alpha_reduction_interface(_df_dict=None) -> None:
#     """Interface Streamlit pour α-diversité avec réduction (SVD, fallback PCA)."""
#     if not st.checkbox("🔬 Afficher α-diversité – Indices & Réduction",
#                        key="show_alpha_reduction"):
#         return

#     st.subheader("🚀 α-diversité – Indices & Réduction")
#     merged = st.session_state.get("last_merged")
#     if merged is None:
#         st.info("ℹ️ Lancez d’abord la fusion Méta+OTU pour pouvoir calculer les indices α.")
#         return

#     # 1) Calcul & affichage des indices α
#     with st.expander("🧮 1) Calcul & Affichage des indices α", expanded=False):
#         otu_df = merged.select_dtypes(include=[float, int])
#         if st.button("Calculer les indices α", key="alpha_calc_btn"):
#             if otu_df.empty:
#                 st.error("❌ Aucune donnée numérique pour calculer les indices α.")
#             else:
#                 df_alpha = diversity_index_calcul(otu_df)
#                 st.session_state["alpha_reduction_df_alpha"] = df_alpha
#                 st.success("✅ Indices α calculés")
#                 st.dataframe(df_alpha)

#     # 2) Fusion env/indices α + SVD
#     with st.expander("🔢 2) Fusion env/indices α + SVD", expanded=False):
#         if st.button("Fusionner & lancer SVD", key="alpha_svd_btn"):
#             df_alpha = st.session_state.get("alpha_reduction_df_alpha")
#             if df_alpha is None:
#                 st.error("❌ Vous devez d'abord calculer les indices α (étape 1).")
#             elif merged.shape[1] < 4:
#                 st.error("❌ Fusion Méta+OTU trop petite pour extraire les variables env.")
#             else:
#                 env_var  = merged.iloc[:, -3:]
#                 otu_only = merged.iloc[:, :-3].select_dtypes(include=[float, int])

#                 n_comp  = min(5, max(1, otu_only.shape[1]))
#                 cols_sv = [f"Comp{i+1}" for i in range(n_comp)]
#                 try:
#                     svd     = SVD(n_components=n_comp)
#                     reduced = svd.transform(otu_only.values)
#                     df_red  = pd.DataFrame(reduced, index=otu_only.index, columns=cols_sv)
#                     st.success("✅ SVD réussie.")
#                 except np.linalg.LinAlgError:
#                     st.warning("⚠️ SVD échouée, fallback PCA.")
#                     otu_imp = otu_only.fillna(otu_only.mean())
#                     pca     = PCA(n_components=n_comp)
#                     reduced = pca.fit_transform(otu_imp.values)
#                     df_red  = pd.DataFrame(reduced, index=otu_imp.index, columns=cols_sv)

#                 df_all = df_red.merge(env_var, left_index=True, right_index=True)
#                 df_all = df_all.merge(df_alpha, left_index=True, right_index=True)
#                 df_all.columns = df_all.columns.astype(str)
#                 st.write("**Table fusionnée (réduction + env + indices α) :**")
#                 st.dataframe(df_all)
           
# from sklearn.base import BaseEstimator, TransformerMixin

# class SVD(BaseEstimator, TransformerMixin):
#     """Transformer SVD pour réduction de dimension."""
#     def __init__(self, n_components: int):
#         self.n_components = n_components

#     def fit(self, X, y=None):
#         return self

#     def transform(self, X):
#         U, S, Vt = np.linalg.svd(X, full_matrices=False)
#         return U[:, :self.n_components] * S[:self.n_components]


# def diversity_index_calcul(dataset: pd.DataFrame) -> pd.DataFrame:
#     """Calcule les indices α pour chaque échantillon."""
#     div = pd.DataFrame(index=dataset.index)
#     div['Species_Richness'] = dataset.apply(lambda x: sobs(x.values), axis=1)
#     div['Shannon_Index']    = dataset.apply(lambda x: shannon(x.values), axis=1)
#     div['Simpson_Index']    = dataset.apply(lambda x: simpson(x.values), axis=1)
#     div['Margalef_Index']   = dataset.apply(lambda x: margalef(x.values), axis=1)
#     return div


# def alpha_reduction_interface(_df_dict=None) -> None:
#     """Interface Streamlit pour α-diversité avec boutons explicites."""
#     # Afficher/masquer tout le bloc
#     if not st.checkbox("🔬 Afficher α-diversité – Indices & Réduction", key="show_alpha_reduction"):
#         return

#     st.subheader("🚀 α-diversité – Indices & Réduction")
#     merged = st.session_state.get("last_merged")
#     if merged is None:
#         st.info("ℹ️ Lancez d’abord la fusion Méta+OTU pour pouvoir calculer les indices α.")
#         return

#     # 1) Calcul & affichage des indices α
#     with st.expander("🧮 1) Calcul & Affichage des indices α", expanded=False):
#         otu_df = merged.select_dtypes(include=[float, int])
#         if st.button("Calculer les indices α", key="alpha_calc_btn"):
#             if otu_df.empty:
#                 st.error("❌ Aucune donnée numérique pour calculer les indices α.")
#             else:
#                 df_alpha = diversity_index_calcul(otu_df)
#                 st.session_state["alpha_reduction_df_alpha"] = df_alpha
#                 st.success("✅ Indices α calculés")
#                 st.dataframe(df_alpha)

#     # 2) Fusion env/indices α + SVD
#     with st.expander("🔢 2) Fusion env/indices α + SVD", expanded=False):
#         if st.button("Fusionner & lancer SVD", key="alpha_svd_btn"):
#             df_alpha = st.session_state.get("alpha_reduction_df_alpha")
#             if df_alpha is None:
#                 st.error("❌ Vous devez d'abord calculer les indices α (étape 1).")
#             elif merged.shape[1] < 4:
#                 st.error("❌ Fusion Méta+OTU trop petite pour extraire les variables env.")
#             else:
#                 # Extraction
#                 env_var  = merged.iloc[:, -3:]
#                 otu_only = merged.iloc[:, :-3].select_dtypes(include=[float, int])

#                 # SVD ou fallback PCA
#                 n_comp  = 5
#                 cols_sv = [f"Comp{i+1}" for i in range(n_comp)]
#                 try:
#                     svd     = SVD(n_components=n_comp)
#                     reduced = svd.transform(otu_only.values)
#                     df_red  = pd.DataFrame(reduced, index=otu_only.index, columns=cols_sv)
#                     st.success("✅ SVD réussie.")
#                 except np.linalg.LinAlgError:
#                     st.warning("⚠️ SVD échouée, fallback PCA.")
#                     otu_imp = otu_only.fillna(otu_only.mean())
#                     pca     = PCA(n_components=n_comp)
#                     reduced = pca.fit_transform(otu_imp.values)
#                     df_red  = pd.DataFrame(reduced, index=otu_imp.index, columns=cols_sv)

#                 # Fusion finale
#                 df_all = df_red.merge(env_var, left_index=True, right_index=True)
#                 df_all = df_all.merge(df_alpha, left_index=True, right_index=True)
#                 df_all.columns = df_all.columns.astype(str)

#                 st.write("**Table fusionnée (réduction + env + indices α) :**")
#                 st.dataframe(df_all)

    # # ─── Entraînement du modèle ────────────────────────────────────────────────
    # mdl = sml.sml_models(X, ambi_v1v2)

    # # ─── 3) SHAP summary des composantes SVD ────────────────────────────────────
    # with st.expander("🔎 SHAP summary (par classe)", expanded=False):
    #     # on suppose que X et mdl sont déjà définis juste avant
    #     explainer   = shap.Explainer(mdl)
    #     shap_values = explainer(X)

    #     # choix de la classe pour laquelle on affiche le summary
    #     n_classes = shap_values.values.shape[2]
    #     classe = st.selectbox(
    #         "Choisissez la classe SHAP",
    #         list(range(n_classes)),
    #         key="svd_shap_class"
    #     )

    #     # affichage du summary plot
    #     plt.figure(figsize=(8, 6))
    #     shap.summary_plot(
    #         shap_values.values[:, :, classe],
    #         X,
    #         feature_names=X.columns,
    #         show=False
    #     )
    #     st.pyplot(plt.gcf())
    #     plt.clf()


