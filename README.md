# Framework Big Data pour l'Écologie Marine

Projet de conception et déploiement d'un Data Lake pour l'analyse de données de métabarcoding marin, couplé à un module de machine learning pour l'évaluation de la qualité écologique.

Réalisé par **Tahir Sabre Abdoulaye** et **Abdoulaye Diallo** (Master 2 D3S, Université Paris Nanterre).

---

## Structure du Projet

```
framework_OTU/
├── Data/                        # Données brutes (tables OTU + métadonnées)
├── SML/                         # Module Machine Learning (Random Forest, PCoA, SVD)
│   ├── notebooks/               # Notebook d'analyse et classification
│   └── src/                     # Classes Python réutilisables
│       ├── data_preprocessing.py
│       ├── normalization.py     # Normalisation TMM/CSS via R (edgeR, metagenomeSeq)
│       ├── SML_models.py
│       ├── PCOAHandler.py
│       ├── SVDHandler.py
│       └── PCI_Genomics_modeling.py
├── datalake/                    # Pipeline Data Lake (ETL)
│   ├── ingestion/               # Chargement des fichiers bruts vers MinIO
│   ├── formatting/              # Transformation Spark (wide → long, typage)
│   └── usage/                   # Couche usage : jointure OTU × métadonnées
├── infrastructure/
│   └── localstack/              # MinIO (S3-compatible) via Docker Compose
├── site_bio_marine/             # Application Streamlit de visualisation
├── results/                     # Graphiques générés (gitignored sauf .gitkeep)
│   ├── FI/                      # Feature importance plots
│   └── shap/                    # SHAP summary plots
├── demo/                        # Exemples de fichiers CSV nettoyés
├── .env.example                 # Template des variables d'environnement
└── pyproject.toml               # Dépendances Python (Poetry)
```

---

## Prérequis

| Outil | Version minimale |
|---|---|
| Python | 3.12 |
| Poetry | 2.x |
| Docker + Docker Compose | toute version récente |
| R | 4.x (pour les normalisations TMM/CSS) |
| Java (JDK) | 17 (pour Spark) |

---

## Installation

### 1. Cloner le dépôt

```bash
git clone https://github.com/<votre-compte>/framework_OTU.git
cd framework_OTU
```

### 2. Configurer les variables d'environnement

```bash
cp .env.example .env
# Éditez .env avec vos identifiants MinIO
```

### 3. Installer les dépendances Python

```bash
poetry install
```

### 4. Installer les packages R nécessaires

```r
install.packages("BiocManager")
BiocManager::install("edgeR")
BiocManager::install("metagenomeSeq")
```

---

## Démarrage de l'infrastructure

```bash
# Démarrer MinIO
cd infrastructure/localstack
docker-compose up -d
```

**Accès aux services :**
- **MinIO Console** : http://localhost:9001 (user / mot de passe dans `.env`)
- **Application Streamlit** : http://localhost:8501

---

## Pipeline ETL

Les scripts s'exécutent dans l'ordre suivant :

```
[Ingestion] → [Format Metadata] ─┐
                                  ├→ [Join Usage Layer]
             [Format OTUs Spark] ─┘
```

| Étape | Script | Description |
|---|---|---|
| Ingestion | `datalake/ingestion/ingest_raw_to_minio.py` | Upload des fichiers bruts vers MinIO (`raw/`) |
| Format Metadata | `datalake/formatting/format_metadata.py` | Nettoyage et typage via Spark, écriture en Parquet |
| Format OTUs | `datalake/formatting/format_otus_spark.py` | Pivotage wide→long, partitionnement par domaine/marqueur |
| Usage | `datalake/usage/join_otu_metadata.py` | Jointure OTU × métadonnées en couche usage |

Exécution :

```bash
poetry run python datalake/ingestion/ingest_raw_to_minio.py
poetry run python datalake/formatting/format_metadata.py
poetry run python datalake/formatting/format_otus_spark.py
poetry run python datalake/usage/join_otu_metadata.py
```

---

## Module Machine Learning (SML)

Le notebook `SML/notebooks/classification.ipynb` implémente :
- Prétraitement et normalisation (TMM, CSS)
- Réduction de dimension (SVD, PCoA)
- Classification Random Forest avec cross-validation
- Interprétabilité SHAP

```bash
poetry run jupyter lab SML/notebooks/classification.ipynb
```

Les graphiques sont sauvegardés dans `results/FI/` et `results/shap/`.

---

## Application Streamlit

```bash
cd site_bio_marine
poetry run streamlit run run_app.py
```

Fonctionnalités : exploration des OTUs, visualisation des métadonnées, calcul des indices de diversité α/β, interface machine learning interactive.

---

## Note sur les Données

Les fichiers dans `Data/` sont un échantillon représentatif. En raison de leur taille (> 2 Go), les tables d'eucaryotes (V1V2, V4, V9) peuvent ne pas être intégralement incluses.

---

## Publications associées (module SML)

- Braikia et al. — *Efficient Data Preprocessing for Ecological Quality Assessment in Marine Environments*, ICAISE 2024. [DOI](https://doi.org/10.1007/978-3-031-88304-0_49)
- Braikia et al. — *Random Forest Classifier for Marine Biodiversity Analysis*, ISCV 2024. [DOI](https://doi.org/10.1109/ISCV60512.2024.10620111)

---

## Crédits

Le module `SML/` est basé sur les travaux de **Houria Braikia** (Université Paris Dauphine – PSL), distribués sous licence MIT (voir `SML/LICENSE`).
Contact : [houria.braikia@dauphine.psl.eu](mailto:houria.braikia@dauphine.psl.eu)
