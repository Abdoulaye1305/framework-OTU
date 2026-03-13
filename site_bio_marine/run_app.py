import os        
import pickle
import streamlit as st
import pandas as pd

from app.ml_interface import machine_learning_interface

from app.preprocessing import data_cleaning_interface
from app.visualisation import meta_visualization_interface, otu_visualization_interface
from app.diversity import (
    alpha_diversity_interface,
    beta_diversity_interface,
    alpha_network_interface,
    beta_network_interface
)
from app import loader  # ⬅️ lecture robuste

# --- utils d'affichage sûrs pour gros tableaux ---
MAX_PREVIEW = 1000  # nb max de lignes à afficher

def show_df_safely(df: pd.DataFrame):
    n = len(df)
    st.dataframe(df.head(MAX_PREVIEW), use_container_width=True)
    if n > MAX_PREVIEW:
        st.caption(
            f"Affichage tronqué à {MAX_PREVIEW} lignes (total = {n:,}). "
            "Le jeu complet est bien chargé pour les analyses."
        )

# Configuration de la page
st.set_page_config(page_title="Framework Biodiversité Marine", layout="wide")

# Bannière d'accueil
st.markdown("""
    <div style="background: linear-gradient(90deg, #0077b6, #00b4d8); padding: 30px; border-radius: 10px;">
        <h1 style="color:white; text-align:center;">🌊 Framework de Surveillance de la Biodiversité Marine</h1>
        <p style="color:white; text-align:center; font-size:18px;">
            Bienvenue ! Ce site est dédié à l’analyse, la visualisation, le calcul d’indices écologiques et l’exploration par machine learning des données de <strong>métabarcoding</strong> 🧬.<br>
            Si vous êtes ici pour explorer des réseaux, calculer la diversité, coupler des métadonnées et des OTU, ou tester des modèles RF/SHAP… vous êtes au bon endroit !
        </p>
    </div>
""", unsafe_allow_html=True)

st.markdown("""
    <style>
    /* Expander stylisé uniquement pour “Fonctionnalités du framework” */
    div[data-testid="stExpander"]:has(summary:contains("Fonctionnalités du framework")) > details {
        border-radius: 30px;
        padding: 10px 20px;
        font-weight: bold;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
        margin-bottom: 10px;
    }

    div[data-testid="stExpander"]:has(summary:contains("Fonctionnalités du framework")) summary {
        font-size: 17px;
        cursor: pointer;
    }

    /* Mode sombre */
    @media (prefers-color-scheme: dark) {
        div[data-testid="stExpander"]:has(summary:contains("Fonctionnalités du framework")) > details {
            background: linear-gradient(90deg, #001f3f, #0077b6);
            color: #f0f0f0;
            border: 1px solid rgba(255,255,255,0.2);
        }
        div[data-testid="stExpander"]:has(summary:contains("Fonctionnalités du framework")) summary {
            color: #ffffff;
        }
    }

    /* Mode clair */
    @media (prefers-color-scheme: light) {
        div[data-testid="stExpander"]:has(summary:contains("Fonctionnalités du framework")) > details {
            background: linear-gradient(90deg, #cce5ff, #90e0ef);
            color: #1a1a1a;
            border: 1px solid rgba(0, 119, 182, 0.4);
        }
        div[data-testid="stExpander"]:has(summary:contains("Fonctionnalités du framework")) summary {
            color: #1a1a1a;
        }
    }
    </style>
""", unsafe_allow_html=True)

# Expander pour afficher les fonctionnalités
with st.expander("ℹ️ Fonctionnalités du framework", expanded=False):
    choix = st.multiselect(
        "Sections à afficher :",
        ["🔄 Prétraitement", "📊 Statistiques", "🧬 Diversité écologique", "🌐 Réseaux", "🧠 Machine Learning"],
        key="fonctionnalites_select"
    )

    if "🔄 Prétraitement" in choix:
        st.markdown("#### 🔄 Prétraitement des données")
        st.markdown(
            "- Nettoyage : drop NA, conversions numériques, renommage\n"
            "- Normalisation : abondance relative, Z-score\n"
            "- Filtrage interactif\n"
            "- Historique & Undo\n"
            "- Export CSV/TSV"
        )

    if "📊 Statistiques" in choix:
        st.markdown("#### 📊 Statistiques & Visualisations")
        st.markdown(
            "- Histogrammes 2D/3D\n"
            "- PCA, PCOA, UMAP, SVD\n"
            "- Heatmaps, Boxplots\n"
            "- Aperçus tronqués\n"
            "- Export des figures"
        )

    if "🧬 Diversité écologique" in choix:
        st.markdown("#### 🧬 Diversité écologique")
        st.markdown(
            "- α-diversité : Shannon, Simpson, Margalef\n"
            "- β-diversité : Bray-Curtis, Jaccard, Whittaker\n"
            "- Classes AMBI/ISI/NSI/NQI1\n"
            "- Couplage Méta/OTU"
        )

    if "🌐 Réseaux" in choix:
        st.markdown("#### 🌐 Réseaux")
        st.markdown(
            "- Réseau A : rayon = distance cage, couleur = indice α\n"
            "- Réseau B : seuil sur matrice OTU, couleur = métadonnée\n"
            "- Déclinaisons par catégorie\n"
            "- Visualisation interactive"
        )

    if "🧠 Machine Learning" in choix:
        st.markdown("#### 🧠 Machine Learning")
        st.markdown(
            "- Random Forest\n"
            "- SHAP values\n"
            "- Clustering\n"
            "- Préparation des données pour modèles"
        )

st.markdown("---")
st.markdown("""
    <style>
    .explore-button {
        display: inline-block;
        background: linear-gradient(90deg, #00b4d8, #0077b6);
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 30px;
        text-decoration: none !important; /* supprime le soulignement */
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
    }
    .button-container {
        text-align: center;
        margin-top: 30px;
    }
    </style>

    <div class="button-container">
        <a href="#" class="explore-button">🚀 <span style="color:white;">Commencer l’exploration des données</span></a>
    </div>
""", unsafe_allow_html=True)

# Dossiers
TRAITE_DIR = "data_traite"
UPLOAD_DIR = "uploads_tmp"
os.makedirs(TRAITE_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialisation de l'état
if "preprocessed_data" not in st.session_state:
    st.session_state["preprocessed_data"] = {
        "meta": {}, "otu": {},
        "meta_traite": {}, "otu_traite": {}
    }
preprocessed_data = st.session_state["preprocessed_data"]

# Rechargement des données déjà traitées
for fname in os.listdir(TRAITE_DIR):
    if fname.endswith(".pkl"):
        with open(os.path.join(TRAITE_DIR, fname), "rb") as f:
            df = pickle.load(f)
            label = fname.replace(".pkl", "")
            if fname.startswith("meta_"):
                preprocessed_data["meta_traite"][label] = df
            elif fname.startswith("otu_"):
                preprocessed_data["otu_traite"][label] = df

st.markdown("""
    <style>
    /* Expander stylisé pour chargement de données */
    div[data-testid="stExpander"] > details {
        background: linear-gradient(90deg, #0077b6, #00b4d8);
        border-radius: 30px;
        padding: 10px 16px;
        border: 1px solid rgba(0, 119, 182, 0.4);
        color: white;
        font-weight: bold;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
        margin-bottom: 10px;
    }

    div[data-testid="stExpander"] summary {
        font-size: 17px;
        color: white;
        cursor: pointer;
    }

    /* Mode clair */
    @media (prefers-color-scheme: light) {
        div[data-testid="stExpander"] > details {
            background: linear-gradient(90deg, #cce5ff, #90e0ef);
            color: #1a1a1a;
            border: 1px solid rgba(0, 119, 182, 0.4);
        }
        div[data-testid="stExpander"] summary {
            color: #1a1a1a;
        }
    }
    </style>
""", unsafe_allow_html=True)

# Sidebar : Chargement des données
st.sidebar.markdown("""
    <style>
    .load-button {
        display: inline-block;
        background: linear-gradient(90deg, #0077b6, #00b4d8);
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 30px;
        text-decoration: none !important;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
        margin-bottom: 20px;
    }
    .load-container {
        text-align: center;
        margin-top: 10px;
    }
    </style>

    <div class="load-container">
        <div class="load-button">📁 Chargement des données</div>
    </div>
""", unsafe_allow_html=True)

# 📝 Note explicative
st.markdown("""
    <style>
    .note-explicative {
        padding: 12px 18px;
        border-radius: 12px;
        font-size: 14px;
        font-weight: 500;
        margin-bottom: 15px;
        box-shadow: 0px 2px 6px rgba(0,0,0,0.1);
        transition: all 0.3s ease;
    }

    /* Mode sombre */
    @media (prefers-color-scheme: dark) {
        .note-explicative {
            background-color: rgba(0, 119, 182, 0.2);
            color: #f0f0f0;
            border: 1px solid rgba(0, 119, 182, 0.4);
        }
    }

    /* Mode clair */
    @media (prefers-color-scheme: light) {
        .note-explicative {
            background-color: #e0f7fa;
            color: #1a1a1a;
            border: 1px solid rgba(0, 119, 182, 0.3);
        }
    }
    </style>
""", unsafe_allow_html=True)

st.sidebar.markdown("""
<div class='note-explicative'>
ℹ️ <b>Note :</b> Si vous chargez des <b>données brutes</b>, vous aurez accès à la section <b>Prétraitement</b>.<br>
Dans le cas contraire (données déjà filtrées), cette section sera désactivée.
</div>
""", unsafe_allow_html=True)

# Fonction d’ingestion sécurisée
def _safe_ingest_to(kind: str, fileobj, suffix: str):
    tmp_path = os.path.join(UPLOAD_DIR, fileobj.name)
    with open(tmp_path, "wb") as out:
        out.write(fileobj.read())
    df = loader.read_from_path(tmp_path)
    label = fileobj.name.replace(".", "_") + suffix
    key = f"{kind}" if suffix == "_brut" else f"{kind}_traite"
    preprocessed_data[key][label] = df

# 🔹 Données brutes (prétraitement)
with st.sidebar.expander("🔹 Données brutes (prétraitement)", expanded=False):
    raw_meta = st.file_uploader("📄 Métadonnées brutes", type=["csv","tsv","txt"], accept_multiple_files=True, key="raw_meta")
    raw_otu  = st.file_uploader("🧬 OTU brutes", type=["csv","tsv","txt"], accept_multiple_files=True, key="raw_otu")
    if raw_meta:
        for f in raw_meta:
            try:
                _safe_ingest_to("meta", f, "_brut")
            except Exception as e:
                st.sidebar.error(f"❌ Échec chargement brut {getattr(f,'name','<inconnu>')} : {e}")
    if raw_otu:
        for f in raw_otu:
            try:
                _safe_ingest_to("otu", f, "_brut")
            except Exception as e:
                st.sidebar.error(f"❌ Échec chargement brut {getattr(f,'name','<inconnu>')} : {e}")

# 🔹 Données déjà filtrées (analyses)
with st.sidebar.expander("🔹 Données déjà filtrées (analyses)", expanded=False):
    filt_meta = st.file_uploader("📄 Métadonnées filtrées", type=["csv","tsv","txt"], accept_multiple_files=True, key="filt_meta")
    filt_otu  = st.file_uploader("🧬 OTU filtrées", type=["csv","tsv","txt"], accept_multiple_files=True, key="filt_otu")
    if filt_meta:
        for f in filt_meta:
            try:
                _safe_ingest_to("meta", f, "_filtré")
            except Exception as e:
                st.sidebar.error(f"❌ Échec chargement filtré {getattr(f,'name','<inconnu>')} : {e}")
    if filt_otu:
        for f in filt_otu:
            try:
                _safe_ingest_to("otu", f, "_filtré")
            except Exception as e:
                st.sidebar.error(f"❌ Échec chargement filtré {getattr(f,'name','<inconnu>')} : {e}")

# 🔹 Données distantes (MinIO)
from minio import Minio
import io
import pandas as pd

# Initialisation des états
if "minio_connected" not in st.session_state:
    st.session_state["minio_connected"] = False
if "minio_client" not in st.session_state:
    st.session_state["minio_client"] = None
if "minio_bucket" not in st.session_state:
    st.session_state["minio_bucket"] = None
if "minio_path" not in st.session_state:
    st.session_state["minio_path"] = ""
if "selected_file" not in st.session_state:
    st.session_state["selected_file"] = None

with st.sidebar.expander("🔹 Données distantes (MinIO)", expanded=False):
    st.markdown("Importez vos fichiers directement depuis MinIO (stockage distant).")

    # --- Connexion ---
    if not st.session_state["minio_connected"]:
        minio_host = st.text_input("🔌 Host MinIO", value="minio:9000")
        access_key = st.text_input("🗝️ Access Key", value="", key="minio_access")
        secret_key = st.text_input("🔒 Secret Key", value="", type="password", key="minio_secret")

        if st.button("🔗 Se connecter à MinIO"):
            try:
                client = Minio(minio_host, access_key=access_key, secret_key=secret_key, secure=False)
                client.list_buckets()  # test connexion

                # Masquer immédiatement les champs
                st.session_state["minio_connected"] = True
                st.session_state["minio_client"] = client

                st.success("✅ Connexion réussie")

                st.rerun()  

            except Exception:
                st.error("❌ Mot de passe ou identifiant incorrect. Veuillez vérifier vos informations.")

    # --- Navigation et import ---
    if st.session_state["minio_connected"] and st.session_state["minio_client"]:
        client = st.session_state["minio_client"]

        # Choix du bucket
        buckets = client.list_buckets()
        bucket_names = [b.name for b in buckets]
        st.session_state["minio_bucket"] = st.selectbox("📦 Choisir un bucket", bucket_names)

        bucket = st.session_state["minio_bucket"]

        # Champ chemin manuel
        st.session_state["minio_path"] = st.text_input(
            "📁 Chemin dans le bucket (optionnel)",
            value=st.session_state["minio_path"]
        )

        # --- Bouton retour en arrière ---
        if st.session_state["minio_path"] != "":
            if st.button("⬅️ Retour en arrière"):
                path = st.session_state["minio_path"].rstrip("/")
                parent = "/".join(path.split("/")[:-1])
                st.session_state["minio_path"] = parent + "/" if parent else ""
                st.session_state["selected_file"] = None
                st.rerun()

        # Liste des objets
        try:
            objects = client.list_objects(bucket, prefix=st.session_state["minio_path"], recursive=False)
            folders = []
            files = []

            for obj in objects:
                name = obj.object_name[len(st.session_state["minio_path"]):]
                if "/" in name:
                    folder = name.split("/")[0] + "/"
                    if folder not in folders:
                        folders.append(folder)
                else:
                    files.append(name)

            st.markdown("### 📂 Contenu du dossier")

            # --- Dossiers (un seul clic) ---
            for folder in sorted(folders):
                if st.button(f"📁 {folder}", key=f"folder_{folder}"):
                    st.session_state["minio_path"] += folder
                    st.session_state["selected_file"] = None
                    st.rerun()

            # --- Fichiers (un seul clic) ---
            for file in sorted(files):
                if st.button(f"📄 {file}", key=f"file_{file}"):
                    st.session_state["selected_file"] = file
                    st.rerun()

            # --- Import du fichier sélectionné ---
            if st.session_state["selected_file"]:
                selected_file = st.session_state["selected_file"]
                full_path = st.session_state["minio_path"] + selected_file

                st.markdown(f"### 📥 Importer : `{selected_file}`")

                col1, col2 = st.columns(2)
                with col1:
                    source_type = st.radio("Type de données", ["Métadonnées", "OTU"], horizontal=True)
                with col2:
                    etat = st.radio("État du fichier", ["Brut", "Filtré"], horizontal=True)

                if st.button("📥 Importer ce fichier maintenant"):
                    try:
                        response = client.get_object(bucket, full_path)
                        data = response.read()
                        ext = selected_file.lower().split(".")[-1]

                        if ext == "parquet":
                            df = pd.read_parquet(io.BytesIO(data))
                        else:
                            df = loader.read_uploaded_stream(io.BytesIO(data))
                        
                        suffix = "_brut" if etat == "Brut" else "_filtré"
                        label = selected_file.replace(".", "_") + "_minio" + suffix
                        key = "meta" if source_type == "Métadonnées" else "otu"
                        target = key if suffix == "_brut" else f"{key}_traite"

                        preprocessed_data[target][label] = df
                        st.success(f"✅ Fichier importé : {selected_file}")

                    except Exception as e:
                        st.error(f"❌ Erreur lecture fichier : {e}")

        except Exception as e:
            st.error(f"❌ Erreur de navigation : {e}")

st.markdown("""
    <style>
    /* Style général des onglets */
    button[role="tab"] {
        background-color: rgba(0, 119, 182, 0.15) !important;
        font-weight: bold;
        border: 1px solid rgba(0, 119, 182, 0.4) !important;
        padding: 10px 20px;
        margin: 0 5px;
        border-radius: 30px;
        transition: background 0.3s ease, border 0.3s ease;
    }

    /* Texte en mode clair */
    @media (prefers-color-scheme: light) {
        button[role="tab"] {
            color: #1a1a1a !important;  /* noir lisible en clair */
        }
    }

    /* Texte en mode sombre */
    @media (prefers-color-scheme: dark) {
        button[role="tab"] {
            color: #ffffff !important;  /* blanc pur en sombre */
        }
    }

    /* Onglet actif */
    button[aria-selected="true"] {
        background-color: #023e8a !important;
        color: #ffffff !important;
        border: 1px solid #023e8a !important;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.2);
        border-bottom: 3px solid red;
    }

    /* Onglet au survol */
    button[role="tab"]:hover {
        background-color: #0096c7 !important;
        color: #ffffff !important;
        border: 1px solid #0096c7 !important;
    }
    </style>
""", unsafe_allow_html=True)

# Affichage principal : 4 onglets
tabs = st.tabs([
    "🧬 Métadonnées",
    "🦠 Tables OTU",
    "🔗 Couplage Méta/OTU",
    "🕸️ Réseau α/β",
    "🧠 Machine Learning"
])

# --- Onglet Métadonnées ---
st.markdown("""
    <style>
    .section-title {
        display: inline-block;
        background: linear-gradient(90deg, #0077b6, #00b4d8);
        color: white;
        font-size: 20px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 30px;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
        border-bottom: 3px solid red;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

with tabs[0]:
    st.markdown("<div class='section-title'>📑 Métadonnées</div>", unsafe_allow_html=True)
     
    # # 🔎 Debug léger pour voir ce que Streamlit a en mémoire
    # st.write("🔍 META BRUT :", list(preprocessed_data["meta"].keys()))
    # st.write("🔍 META TRAITÉ :", list(preprocessed_data["meta_traite"].keys()))      
    
    all_meta = {**preprocessed_data["meta"], **preprocessed_data["meta_traite"]}
    if not all_meta:
        st.info("Aucun fichier de métadonnées chargé.")
    else:
        mt = st.tabs(list(all_meta.keys()))
        for tab, label in zip(mt, all_meta.keys()):
            with tab:
                df = all_meta[label]
                st.markdown(f"### {label}")
                show_df_safely(df)

                # Aperçu rapide...
                with st.expander("🔍 Aperçu rapide des données", expanded=False):
                    opts = st.multiselect(
                        "Champs à afficher :",
                        ["📏 Dimensions","🧾 Noms des colonnes","🧬 Types de données","📉 Valeurs manquantes"],
                        key=f"meta_prev_{label}"
                    )
                    if "📏 Dimensions" in opts:       st.write(df.shape)
                    if "🧾 Noms des colonnes" in opts: st.write(df.columns.tolist())
                    if "🧬 Types de données" in opts:  st.write(df.dtypes.astype(str))
                    if "📉 Valeurs manquantes" in opts: st.write(df.isna().sum().to_frame("Missing"))

                # --- Export vers MinIO ---
                with st.expander("📤 Exporter cette table vers MinIO", expanded=False):

                    if not st.session_state.get("minio_connected", False):
                        st.warning("⚠️ Veuillez d’abord vous connecter à MinIO dans la section dédiée.")
                    else:
                        export_format = st.selectbox(
                            "Format d’export",
                            ["csv", "tsv", "txt"],
                            key=f"export_format_{label}"
                        )

                        # Détection automatique du type
                        data_type = "meta" if "meta" in label.lower() else "otu"

                        # Construction du chemin MinIO
                        base_dir = "Données_telechargees_depuis_streamlit"
                        target_dir = f"{base_dir}/{data_type}/"

                        # Nom du fichier
                        file_ext = export_format
                        file_name = f"{label}.{file_ext}"

                        # Conversion du DataFrame en bytes
                        if export_format == "csv":
                            content = df.to_csv(index=True).encode("utf-8")
                            mime = "text/csv"
                        elif export_format == "tsv":
                            content = df.to_csv(index=True, sep="\t").encode("utf-8")
                            mime = "text/tab-separated-values"
                        else:
                            content = df.to_csv(index=True, sep="\t").encode("utf-8")
                            mime = "text/plain"

                        # Upload MinIO
                        if st.button("📤 Envoyer vers MinIO", key=f"export_minio_btn_{label}"):

                            try:
                                client = st.session_state["minio_client"]
                                bucket = st.session_state["minio_bucket"]

                                # Vérifier si le dossier existe (MinIO ne gère pas les dossiers → on crée un objet vide)
                                folder_path = target_dir
                                if not any(obj.object_name.startswith(folder_path) for obj in client.list_objects(bucket, prefix=folder_path)):
                                    client.put_object(
                                        bucket,
                                        folder_path,
                                        io.BytesIO(b""),
                                        length=0
                                    )

                                # Upload du fichier
                                full_path = f"{target_dir}{file_name}"
                                client.put_object(
                                    bucket,
                                    full_path,
                                    io.BytesIO(content),
                                    length=len(content),
                                    content_type=mime
                                )

                                st.success(f"✅ Fichier exporté dans MinIO : `{full_path}`")

                            except Exception as e:
                                st.error(f"❌ Erreur lors de l’export vers MinIO : {e}")

                # Prétraitement...
                is_raw = label in preprocessed_data["meta"]
                if is_raw:
                    pre = st.checkbox(f"🛠️ Prétraitement - {label}", key=f"pre_meta_{label}")
                    if pre:
                        df = data_cleaning_interface(label, df)
                        etps = st.session_state.get(f"{label}_etapes", [])
                        if etps:
                            with st.expander("🔍 Aperçu après prétraitement", expanded=False):
                                post = st.multiselect(
                                    "Champs après prétraitement :",
                                    ["📏 Dimensions", "🧾 Noms des colonnes", "🧬 Types", "📉 Valeurs manquantes"],
                                    key=f"meta_post_prev_{label}"
                                )
                                if "📏 Dimensions" in post:       st.write(df.shape)
                                if "🧾 Noms des colonnes" in post: st.write(df.columns.tolist())
                                if "🧬 Types" in post:            st.write(df.dtypes.astype(str))
                                if "📉 Valeurs manquantes" in post: st.write(df.isna().sum().to_frame("Missing"))

                            if st.button("✅ Terminer & enregistrer", key=f"save_meta_{label}"):
                                new = label.replace("_brut", "_filtré")
                                preprocessed_data["meta_traite"][new] = df
                                st.success("Traitement enregistré !")
                                st.rerun()

                meta_visualization_interface(label, df)

# --- Onglet OTU ---
st.markdown("""
    <style>
    .section-title {
        display: inline-block;
        background: linear-gradient(90deg, #0077b6, #00b4d8);
        color: white;
        font-size: 20px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 30px;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
        border-bottom: 3px solid red;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

with tabs[1]:
    st.markdown("<div class='section-title'>🧬 Tables OTU</div>", unsafe_allow_html=True)
    
    all_otu = {**preprocessed_data["otu"], **preprocessed_data["otu_traite"]}
    if not all_otu:
        st.info("Aucun fichier OTU chargé.")
    else:
        ot = st.tabs(list(all_otu.keys()))
        for tab, label in zip(ot, all_otu.keys()):
            with tab:
                df = all_otu[label]
                st.markdown(f"### {label}")
                show_df_safely(df)

                # Aperçu rapide...
                with st.expander("🔍 Aperçu rapide des données", expanded=False):
                    opts = st.multiselect(
                        "Champs à afficher :",
                        ["📏 Dimensions","🧾 Noms des colonnes","🧬 Types de données","📉 Valeurs manquantes"],
                        key=f"otu_prev_{label}"
                    )
                    if "📏 Dimensions" in opts:       st.write(df.shape)
                    if "🧾 Noms des colonnes" in opts: st.write(df.columns.tolist())
                    if "🧬 Types de données" in opts:  st.write(df.dtypes.astype(str))
                    if "📉 Valeurs manquantes" in opts: st.write(df.isna().sum().to_frame("Missing"))

                # --- Export vers MinIO ---
                with st.expander("📤 Exporter cette table vers MinIO", expanded=False):

                    if not st.session_state.get("minio_connected", False):
                        st.warning("⚠️ Veuillez d’abord vous connecter à MinIO dans la section dédiée.")
                    else:
                        export_format = st.selectbox(
                            "Format d’export",
                            ["csv", "tsv", "txt"],
                            key=f"export_format_{label}"
                        )

                        # Détection automatique du type
                        data_type = "meta" if "meta" in label.lower() else "otu"

                        # Construction du chemin MinIO
                        base_dir = "Données_telechargees_depuis_streamlit"
                        target_dir = f"{base_dir}/{data_type}/"

                        # Nom du fichier
                        file_ext = export_format
                        file_name = f"{label}.{file_ext}"

                        # Conversion du DataFrame en bytes
                        if export_format == "csv":
                            content = df.to_csv(index=True).encode("utf-8")
                            mime = "text/csv"
                        elif export_format == "tsv":
                            content = df.to_csv(index=True, sep="\t").encode("utf-8")
                            mime = "text/tab-separated-values"
                        else:
                            content = df.to_csv(index=True, sep="\t").encode("utf-8")
                            mime = "text/plain"

                        # Upload MinIO
                        if st.button("📤 Envoyer vers MinIO", key=f"export_minio_btn_{label}"):

                            try:
                                client = st.session_state["minio_client"]
                                bucket = st.session_state["minio_bucket"]

                                # Vérifier si le dossier existe (MinIO ne gère pas les dossiers → on crée un objet vide)
                                folder_path = target_dir
                                if not any(obj.object_name.startswith(folder_path) for obj in client.list_objects(bucket, prefix=folder_path)):
                                    client.put_object(
                                        bucket,
                                        folder_path,
                                        io.BytesIO(b""),
                                        length=0
                                    )

                                # Upload du fichier
                                full_path = f"{target_dir}{file_name}"
                                client.put_object(
                                    bucket,
                                    full_path,
                                    io.BytesIO(content),
                                    length=len(content),
                                    content_type=mime
                                )

                                st.success(f"✅ Fichier exporté dans MinIO : `{full_path}`")

                            except Exception as e:
                                st.error(f"❌ Erreur lors de l’export vers MinIO : {e}")

                # Prétraitement...
                is_raw = label in preprocessed_data["otu"]
                if is_raw:
                    pre = st.checkbox(f"🛠️ Prétraitement - {label}", key=f"pre_otu_{label}")
                    if pre:
                        df = data_cleaning_interface(label, df)
                        etps = st.session_state.get(f"{label}_etapes", [])
                        if etps:
                            with st.expander("🔍 Aperçu après prétraitement", expanded=False):
                                post = st.multiselect(
                                    "Champs après prétraitement :",
                                    ["📏 Dimensions","🧾 Noms des colonnes","🧬 Types","📉 Valeurs manquantes"],
                                    key=f"otu_post_prev_{label}"
                                )
                                if "📏 Dimensions" in post:       st.write(df.shape)
                                if "🧾 Noms des colonnes" in post: st.write(df.columns.tolist())
                                if "🧬 Types" in post:            st.write(df.dtypes.astype(str))
                                if "📉 Valeurs manquantes" in post: st.write(df.isna().sum().to_frame("Missing"))

                            if st.button("✅ Terminer & enregistrer", key=f"save_otu_{label}"):
                                new = label.replace("_brut", "_filtré")
                                preprocessed_data["otu_traite"][new] = df
                                st.success("Traitement enregistré !")
                                st.rerun()                    

                otu_visualization_interface(label, df)
                
# --- Onglet Couplage Méta/OTU ---
st.markdown("""
    <style>
    .section-title {
        display: inline-block;
        background: linear-gradient(90deg, #0077b6, #00b4d8);
        color: white;
        font-size: 20px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 30px;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
        border-bottom: 3px solid red;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

with tabs[2]:
    st.markdown("<div class='section-title'>🔗 Couplage Méta/OTU</div>", unsafe_allow_html=True)

    metas = list(preprocessed_data["meta"].keys()) + list(preprocessed_data["meta_traite"].keys())
    otus  = list(preprocessed_data["otu"].keys())  + list(preprocessed_data["otu_traite"].keys())

    if not metas or not otus:
        st.info("📌 Chargez au moins un fichier Méta **et** un fichier OTU pour fusionner.")
    else:
        # Sélection Méta & OTU
        m_choice = st.selectbox("Choisir un jeu de métadonnées", metas, key="merge_meta")
        o_choice = st.selectbox("Choisir un jeu d'OTU",           otus,  key="merge_otu")

        df_meta = preprocessed_data["meta"].get(m_choice, preprocessed_data["meta_traite"].get(m_choice))
        df_otu  = preprocessed_data["otu"].get(o_choice, preprocessed_data["otu_traite"].get(o_choice))

        # On remet l'ancien index comme colonne pour le joindre si besoin
        meta_for_merge = df_meta.reset_index()
        otu_for_merge  = df_otu.reset_index()

        # Détecter toutes les clés communes (colonnes + anciens index)
        common = set(meta_for_merge.columns).intersection(otu_for_merge.columns)
        join_key = st.selectbox(
            "Clé de jointure",
            sorted(common) if common else ["Aucune clé commune"],
            key="join_key"
        )

        if join_key != "Aucune clé commune":
            how = st.radio("Type de jointure", ["inner", "left", "right", "outer"],
                           horizontal=True, key="join_how")

            # Fusionner
            if st.button("🔄 Fusionner", key="do_fusion"):
                merged = pd.merge(meta_for_merge, otu_for_merge, on=join_key, how=how)
                st.session_state["last_merged"] = merged
                st.session_state["fusion_open"]  = True

            if "fusion_open" not in st.session_state:
                st.session_state["fusion_open"] = False

            with st.expander("🛠️ Résultats de la fusion", expanded=st.session_state["fusion_open"]):
                dfm = st.session_state.get("last_merged")
                if dfm is None:
                    st.info("Appuyez sur **Fusionner** pour afficher le résultat.")
                else:
                    st.success(f"Fusion réussie : {dfm.shape[0]} lignes × {dfm.shape[1]} colonnes")
                    show_df_safely(dfm)

                    fmt = st.radio("Format d’export fusion", ["CSV","TSV","TXT"], key="fusion_fmt", horizontal=True)
                    if fmt == "CSV":
                        data = dfm.to_csv(index=False).encode("utf-8"); mime="text/csv"; ext="csv"
                    elif fmt == "TSV":
                        data = dfm.to_csv(sep="\t", index=False).encode("utf-8"); mime="text/tab-separated-values"; ext="tsv"
                    else:
                        data = dfm.to_csv(sep="\t", index=True).encode("utf-8"); mime="text/plain"; ext="txt"

                    st.download_button(f"📄 Télécharger la fusion ({ext.upper()})",
                                       data=data, file_name=f"fusion_meta_otu.{ext}", mime=mime)

            # Équilibrer
            if st.button("⚖️ Équilibrer Méta & OTU", key="do_balance"):
                if join_key in df_meta.columns:
                    mb = df_meta[df_meta[join_key].isin(otu_for_merge[join_key])]
                else:
                    mb = df_meta[df_meta.index.isin(otu_for_merge[join_key])]
                if join_key in df_otu.columns:
                    ob = df_otu[df_otu[join_key].isin(meta_for_merge[join_key])]
                else:
                    ob = df_otu[df_otu.index.isin(meta_for_merge[join_key])]
                st.session_state["balance_meta"] = mb
                st.session_state["balance_otu"]  = ob
                st.session_state["balance_open"] = True

            if "balance_open" not in st.session_state:
                st.session_state["balance_open"] = False

            with st.expander("⚖️ Méta & OTU équilibrés", expanded=st.session_state["balance_open"]):
                mb = st.session_state.get("balance_meta")
                ob = st.session_state.get("balance_otu")
                if mb is None or ob is None:
                    st.info("Appuyez sur **Équilibrer Méta & OTU** pour afficher.")
                else:
                    st.write(f"Méta équilibré : {mb.shape} | OTU équilibré : {ob.shape}")
                    show_df_safely(mb)
                    show_df_safely(ob)

                    col1, col2 = st.columns(2)
                    with col1:
                        fmtm = st.radio("Format Méta équilibré", ["CSV","TSV","TXT"], key="bal_fmt_meta", horizontal=True)
                        if st.button("⬇️ Export Méta", key="bal_export_meta"):
                            if fmtm=="CSV":
                                b=mb.to_csv(index=False).encode(); mt="text/csv"; ex="csv"
                            elif fmtm=="TSV":
                                b=mb.to_csv(sep="\t",index=False).encode(); mt="text/tab-separated-values"; ex="tsv"
                            else:
                                b=mb.to_csv(sep="\t", index=True).encode(); mt="text/plain"; ex="txt"
                            st.download_button("Télécharger Méta", data=b, file_name=f"meta_equilibre.{ex}", mime=mt)
                    with col2:
                        fmto = st.radio("Format OTU équilibré", ["CSV","TSV","TXT"], key="bal_fmt_otu", horizontal=True)
                        if st.button("⬇️ Export OTU", key="bal_export_otu"):
                            if fmto=="CSV":
                                b=ob.to_csv(index=False).encode(); mt="text/csv"; ex="csv"
                            elif fmto=="TSV":
                                b=ob.to_csv(sep="\t",index=False).encode(); mt="text/tab-separated-values"; ex="tsv"
                            else:
                                b=ob.to_csv(sep="\t", index=True).encode(); mt="text/plain"; ex="txt"
                            st.download_button("Télécharger OTU", data=b, file_name=f"otu_equilibre.{ex}", mime=mt)

    # --- Diversité α & β ---
    if st.checkbox("🔬 Afficher l'analyse de la diversité (α & β)", key="show_diversity"):
        st.markdown("## 🔍 Analyse de la diversité")
        data_src = st.multiselect(
            "Sélectionner une ou plusieurs tables OTU pour α/β-diversité",
            [
                "OTU filtrées (prétraitées)",
                "Dernière fusion Méta+OTU",
                "OTU équilibrées",
                "Importer un nouveau fichier OTU"
            ],
            key="diversity_src"
        )

        df_dict = {}
        for src in data_src:
            if src == "OTU filtrées (prétraitées)":
                df_dict.update(preprocessed_data["otu_traite"])
            elif src == "Dernière fusion Méta+OTU" and "last_merged" in st.session_state:
                df_dict["fusion"] = st.session_state["last_merged"]
            elif src == "OTU équilibrées" and "balance_otu" in st.session_state:
                df_dict["equilibre"] = st.session_state["balance_otu"]
            elif src == "Importer un nouveau fichier OTU":
                uploaded = st.file_uploader(
                    "Charger un fichier OTU pour la diversité",
                    type=["csv", "tsv", "txt"],
                    accept_multiple_files=True,
                    key="diversity_upload"
                )
                if uploaded:
                    for f in uploaded:
                        try:
                            # Lecture auto-détection
                            df_new = pd.read_csv(f, sep=None, engine="python")
                            name = getattr(f, "name", f"OTU_import_{len(df_dict)}")
                            df_dict[name] = df_new
                        except Exception as e:
                            fname = getattr(f, "name", "<inconnu>")
                            st.error(f"Erreur lecture {fname} : {e}")

        if not df_dict:
            st.info("📌 Sélectionnez au moins une table OTU pour lancer l’analyse.")
        else:
            alpha_diversity_interface(df_dict)
            beta_diversity_interface(df_dict)

# --- Onglet Réseau α/β ---
st.markdown("""
    <style>
    .section-title {
        display: inline-block;
        background: linear-gradient(90deg, #0077b6, #00b4d8);
        color: white;
        font-size: 20px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 30px;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
        border-bottom: 3px solid red;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

with tabs[3]:
    st.markdown("<div class='section-title'>🕸️ Réseau α/β</div>", unsafe_allow_html=True)

    if st.checkbox("🌿 Afficher le réseau α", key="show_alpha_net"):
        alpha_network_interface(preprocessed_data)

    if st.checkbox("🌐 Afficher le réseau β", key="show_beta_net"):
        beta_network_interface(preprocessed_data)

# --- Onglet Machine Learning ---
st.markdown("""
    <style>
    .section-title {
        display: inline-block;
        background: linear-gradient(90deg, #0077b6, #00b4d8);
        color: white;
        font-size: 20px;
        font-weight: bold;
        padding: 12px 24px;
        border-radius: 30px;
        box-shadow: 0px 4px 10px rgba(0, 0, 0, 0.1);
        border-bottom: 3px solid red;
        margin-bottom: 20px;
    }
    </style>
""", unsafe_allow_html=True)

with tabs[4]:
    st.markdown("<div class='section-title'>🧠 Machine Learning</div>", unsafe_allow_html=True)
    machine_learning_interface(preprocessed_data)






