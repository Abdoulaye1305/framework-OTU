from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score,
    cohen_kappa_score,
    recall_score,
    make_scorer,
    silhouette_score,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    GridSearchCV,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.cluster import KMeans

from skbio.stats.ordination import pcoa
from skbio.stats.distance import DistanceMatrix

warnings.filterwarnings("ignore", category=UserWarning)


class Normalization:
    """Normalisation des comptages OTU en pur Python (variantes simplifiées de TMM et CSS)."""

    def tmm_normalization(self, data: pd.DataFrame) -> pd.DataFrame:
        """Variante TMM simplifiée : mise à l'échelle par taille de bibliothèque médiane + log1p."""
        counts = data.copy().astype(float)
        lib_sizes = counts.sum(axis=1)
        lib_sizes[lib_sizes == 0] = 1.0
        median_lib = np.median(lib_sizes) or 1.0
        norm_factors = lib_sizes / median_lib
        norm_counts = np.log1p(counts.div(norm_factors, axis=0))
        norm_counts.index = data.index
        norm_counts.columns = data.columns
        return norm_counts

    def css_normalization(self, data: pd.DataFrame) -> pd.DataFrame:
        """Variante CSS simplifiée : facteur = 75e percentile des abondances non nulles + log1p."""
        counts = data.copy().astype(float)

        def css_factor(row: pd.Series) -> float:
            pos = row[row > 0]
            return float(np.percentile(pos, 75)) if not pos.empty else 1.0

        factors = counts.apply(css_factor, axis=1)
        factors[factors == 0] = 1.0
        norm_counts = np.log1p(counts.div(factors, axis=0))
        norm_counts.index = data.index
        norm_counts.columns = data.columns
        return norm_counts


class DataPreprocessing:
    """
    Prétraitement des tables OTU + métadonnées pour le Machine Learning.
    L'alignement se fait via les colonnes choisies dans l'interface
    (meta_sample_col, otu_sample_col) sans imposer de nom d'index fixe.
    """

    def import_data(self, file_name: str) -> pd.DataFrame:
        """Lecture simple d'un fichier tabulé."""
        return pd.read_csv(
            file_name,
            delimiter="\t",
            decimal=",",
            encoding="latin1",
        )

    INDEX_TOKEN = "__INDEX__"

    @classmethod
    def _extract_sample_ids(
        cls,
        df: pd.DataFrame,
        sample_col: str,
        table_label: str,
    ) -> pd.Series:
        """Lit les identifiants échantillons depuis une colonne ou directement depuis l'index."""
        if sample_col == cls.INDEX_TOKEN:
            return pd.Series(df.index.astype(str), index=df.index)
        if sample_col not in df.columns:
            raise ValueError(
                f"La colonne '{sample_col}' n'existe pas dans la table {table_label}."
            )
        return df[sample_col].astype(str)

    # ------------------------------------------------------------------
    # OTU : lignes = échantillons, colonnes = OTU
    # ------------------------------------------------------------------
    def filter_otu(
        self,
        df_otu: pd.DataFrame,
        sample_col: str,
        filter_R: float,
        filter_C: float,
    ) -> pd.DataFrame:
        """
        Filtre la table OTU selon :

        - profondeur par échantillon (somme des OTU par ligne > filter_R)
        - abondance totale des OTU (somme par colonne > filter_C)

        On suppose ici que chaque ligne = 1 échantillon, et que
        `sample_col` est la colonne qui contient l'ID échantillon.
        """
        df = df_otu.copy()
        sample_ids = self._extract_sample_ids(df, sample_col, "OTU")

        # On met l'index = ID échantillon (mais on garde la colonne pour l’instant)
        df["_sample_id_tmp_"] = sample_ids
        df = df.set_index("_sample_id_tmp_", drop=False)

        # On ne garde que les colonnes numériques pour les filtres R/C
        num_cols = df.select_dtypes(include="number").columns
        if len(num_cols) == 0:
            raise ValueError("Aucune colonne numérique dans la table OTU pour le filtrage.")

        # Filtre sur la profondeur (somme par ligne)
        row_sums = df[num_cols].sum(axis=1)
        df = df.loc[row_sums > float(filter_R), :]

        # Filtre sur l'abondance totale des OTU (somme par colonne)
        col_sums = df[num_cols].sum(axis=0)
        keep_otus = col_sums[col_sums > float(filter_C)].index
        df = df[list(keep_otus) + [c for c in df.columns if c not in num_cols]]

        # L'index reste l'ID échantillon
        return df

    # ------------------------------------------------------------------
    # Méta : log + standardisation + indices écologiques
    # ------------------------------------------------------------------
    def filter_metadata(self, df_meta: pd.DataFrame, sample_col: str) -> pd.DataFrame:
        """
        Log-transform, standardisation, + sélection des indices écologiques.

        `sample_col` : colonne de df_meta qui contient l'identifiant d'échantillon.

        Retourne un DataFrame indexé par l'ID échantillon.
        """
        df = df_meta.copy()
        sample_ids = self._extract_sample_ids(df, sample_col, "Méta")

        # ⚠️ On met l'index directement sur la source d'échantillon sélectionnée
        df.index = sample_ids

        # DataFrame de sortie indexé par ID échantillon
        new_df = pd.DataFrame(index=df.index)

        # Variables environnementales (log + standardisation)
        new_df["Distance_cage_gps"] = np.log1p(df["Distance_cage_gps"])
        new_df["Depth"] = np.log1p(df["Depth"])
        new_df["pH"] = df["pH"]

        scaler = StandardScaler()
        new_df[["Distance_cage_gps", "Depth", "pH"]] = scaler.fit_transform(
            new_df[["Distance_cage_gps", "Depth", "pH"]]
        )

        # Indices écologiques continus
        for col in ["AMBI", "ISI", "NSI", "NQI1"]:
            if col not in df.columns:
                raise ValueError(
                    f"La colonne '{col}' est manquante dans la méta, "
                    "nécessaire pour la modélisation supervisée."
                )

        new_df[["AMBI", "ISI", "NSI", "NQI1"]] = df[["AMBI", "ISI", "NSI", "NQI1"]]

        return new_df

    # ------------------------------------------------------------------
    # Helper : détecter si une série est déjà codée en classes 1..5
    # ------------------------------------------------------------------
    @staticmethod
    def _is_already_class(series: pd.Series) -> bool:
        """
        Renvoie True si la série ressemble déjà à des classes 1..5
        (entiers dans [1, 5] uniquement).
        """
        s = pd.to_numeric(series.dropna(), errors="coerce").dropna()
        if s.empty:
            return False

        s = s.astype(float)
        if not np.all(np.isfinite(s)):
            return False

        # Test "entier"
        if not np.all(np.isclose(s, np.round(s))):
            return False

        ints = np.round(s).astype(int)
        return set(ints).issubset({1, 2, 3, 4, 5})

    # ------------------------------------------------------------------
    # Conversion indices → classes (avec détection auto)
    # ------------------------------------------------------------------
    def bi_to_status(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Convertit les indices AMBI / ISI / NSI / NQI1 en classes 1..5.

        - Si la colonne correspondante est déjà codée en classes (1..5),
          on la laisse telle quelle.
        - Sinon, on applique les seuils classiques.
        """
        df = df.copy()

        # AMBI
        if "AMBI" in df.columns and not self._is_already_class(df["AMBI"]):
            df["AMBI"] = [
                {
                    float(y) < 1.2: 1,
                    1.2 <= float(y) < 3.3: 2,
                    3.3 <= float(y) < 4.3: 3,
                    4.3 <= float(y) < 5.5: 4,
                    float(y) >= 5.5: 5,
                }[True]
                for y in df["AMBI"]
            ]

        # ISI
        if "ISI" in df.columns and not self._is_already_class(df["ISI"]):
            df["ISI"] = [
                {
                    float(y) < 4.5: 5,
                    4.5 <= float(y) < 6.1: 4,
                    6.1 <= float(y) < 7.5: 3,
                    7.5 <= float(y) < 9.6: 2,
                    float(y) >= 9.6: 1,
                }[True]
                for y in df["ISI"]
            ]

        # NSI
        if "NSI" in df.columns and not self._is_already_class(df["NSI"]):
            df["NSI"] = [
                {
                    float(y) < 10: 5,
                    10 <= float(y) < 15: 4,
                    15 <= float(y) < 20: 3,
                    20 <= float(y) < 25: 2,
                    float(y) >= 25: 1,
                }[True]
                for y in df["NSI"]
            ]

        # NQI1
        if "NQI1" in df.columns and not self._is_already_class(df["NQI1"]):
            df["NQI1"] = [
                {
                    float(y) < 0.31: 5,
                    0.31 <= float(y) < 0.49: 4,
                    0.49 <= float(y) < 0.63: 3,
                    0.63 <= float(y) < 0.82: 2,
                    float(y) >= 0.82: 1,
                }[True]
                for y in df["NQI1"]
            ]

        return df

    # ------------------------------------------------------------------
    # Pipeline complet
    # ------------------------------------------------------------------
    def preprocess_data(
        self,
        df_otu: pd.DataFrame,
        df_metadata: pd.DataFrame,
        filter_R: float,
        filter_C: float,
        normalize: str = "",
        meta_sample_col: str = "",
        otu_sample_col: str = "",
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """
        Prétraitement complet OTU + méta.

        Returns
        -------
        otu_filtered_matched : DataFrame
            Données OTU filtrées + méta (indices continus), indexées par ID échantillon.
        otu_status_normalized : DataFrame | None
            Données OTU normalisées + méta avec indices convertis en status (si normalisation).
        """
        if not meta_sample_col:
            raise ValueError("meta_sample_col doit être fourni.")
        if not otu_sample_col:
            raise ValueError("otu_sample_col doit être fourni.")

        # 1) Méta prétraitée (index = ID échantillon)
        meta_proc = self.filter_metadata(df_metadata, sample_col=meta_sample_col)
        meta_proc = meta_proc.dropna(how="any")

        # 2) OTU filtrées (index = ID échantillon)
        otu_filtered = self.filter_otu(
            df_otu,
            sample_col=otu_sample_col,
            filter_R=filter_R,
            filter_C=filter_C,
        )

        # On s'assure que l'index est bien en str des deux côtés
        meta_proc.index = meta_proc.index.astype(str)
        otu_filtered.index = otu_filtered.index.astype(str)

        # 3) Jointure : OTU filtrées + méta (indices continus)
        common_idx = sorted(set(meta_proc.index) & set(otu_filtered.index))
        if not common_idx:
            raise ValueError(
                "Après filtrage, plus aucun échantillon commun entre OTU et méta. "
                "Réduis filter_R / filter_C ou vérifie tes identifiants."
            )

        otu_filtered_matched = otu_filtered.loc[common_idx].join(
            meta_proc.loc[common_idx],
            how="inner",
            lsuffix="_otu",
            rsuffix="_meta",
        )

        # 4) Normalisation optionnelle
        otu_status_normalized: pd.DataFrame | None = None
        if normalize:
            norm = Normalization()
            # On applique la normalisation uniquement sur les colonnes numériques
            # (côté OTU -> avant jointure)
            otu_num = otu_filtered.select_dtypes(include="number")
            if otu_num.empty:
                raise ValueError(
                    "Aucune colonne numérique dans la table OTU pour la normalisation."
                )

            if normalize == "TMM":
                otu_norm_num = norm.tmm_normalization(otu_num)
            elif normalize == "CSS":
                otu_norm_num = norm.css_normalization(otu_num)
            else:
                raise ValueError(f"Unsupported normalization method: {normalize}")

            # On recrée une table OTU normalisée avec les mêmes index
            otu_norm_all = otu_filtered.copy()
            for col in otu_norm_num.columns:
                otu_norm_all[col] = otu_norm_num[col]

            # On refait la jointure avec la méta
            otu_norm_all.index = otu_norm_all.index.astype(str)
            otu_normalized_matched = otu_norm_all.loc[common_idx].join(
                meta_proc.loc[common_idx],
                how="inner",
                lsuffix="_otu",
                rsuffix="_meta",
            )

            # Conversion des indices écologiques en status (avec auto-détection)
            otu_status_normalized = self.bi_to_status(otu_normalized_matched)

        return otu_filtered_matched, otu_status_normalized


class ModelTrainer:
    """
    Random Forest + explication du modèle (importances + SHAP).
    """

    def __init__(self, X: pd.DataFrame, y: pd.Series | np.ndarray, title: str = ""):
        self.X = X
        self.y = y
        self.title = title

    def train_random_forest(
        self,
    ) -> tuple[RandomForestClassifier, dict[str, object]]:
        """
        Entraîne un RF et renvoie modèle + métriques.
        """
        X_train, X_test, y_train, y_test = train_test_split(
            self.X,
            self.y,
            test_size=0.35,
            random_state=0,
            stratify=self.y,
            shuffle=True,
        )

        rf_model = RandomForestClassifier(
            n_estimators=200,
            random_state=0,
        )
        rf_model.fit(X_train, y_train)
        y_pred = rf_model.predict(X_test)

        performance = {
            "F1 Score": round(
                f1_score(y_test, y_pred, average="weighted"),
                3,
            ),
            "Kappa Score": round(
                cohen_kappa_score(y_test, y_pred),
                3,
            ),
            "Recall Score": recall_score(
                y_test,
                y_pred,
                average=None,
            ).tolist(),
        }

        self.mdl_importance(
            rf_model.feature_importances_,
            self.X.columns,
            "Feature Importance ( Random Forest function ) " + self.title,
        )
        return rf_model, performance

    def mdl_importance(
        self,
        importances: np.ndarray,
        feature_names: list[str] | pd.Index,
        title: str,
    ) -> None:
        """
        Trace un barplot d'importance de variables (top 20) et sauvegarde en PNG.
        """
        importance_df = pd.DataFrame(
            {"Feature": feature_names, "Importance": importances}
        ).sort_values("Importance", ascending=False)

        importance_df_filtered = importance_df.head(20)

        plt.figure(figsize=(18, 12))
        plt.title(title, fontsize=25)
        bars = plt.bar(
            importance_df_filtered["Feature"],
            importance_df_filtered["Importance"],
            color="skyblue",
        )
        plt.xticks(rotation=90, fontsize=20)
        plt.yticks(fontsize=20)
        plt.xlabel("Variables", fontsize=25)
        plt.ylabel("Importance", fontsize=25)
        plt.tight_layout()

        for bar in bars:
            yval = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                yval + 0.01 * yval,
                f"{yval:.2f}",
                va="bottom",
                ha="center",
                fontsize=8,
            )

        underscore_text = lambda text: "_".join(text.split())
        plt.savefig(
            underscore_text("../results/FI/" + title + ".png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    def explain_with_shap(
        self,
        rf_model: RandomForestClassifier,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Calcule les valeurs SHAP et génère une heatmap de features importantes.
        """
        explainer = shap.Explainer(rf_model)
        shap_values = explainer(X)
        shap_importance = np.abs(shap_values.values).mean(axis=0).mean(axis=1)

        self.mdl_importance(
            shap_importance,
            X.columns,
            "Feature Importance ( SHAP ) " + self.title,
        )

        mean_shap_per_class = np.abs(shap_values.values).mean(axis=0)
        df_shap = pd.DataFrame(
            mean_shap_per_class,
            index=X.columns,
            columns=[f"Class_{i+2}" for i in range(mean_shap_per_class.shape[1])],
        )

        top_features = (
            df_shap.abs().mean(axis=1).sort_values(ascending=False).head(5).index
        )
        df_shap_top = df_shap.loc[top_features]

        plt.figure(figsize=(12, max(6, 0.3 * len(top_features))))
        sns.heatmap(
            df_shap_top,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            cbar_kws={"label": "Mean |SHAP|"},
        )
        plt.title("SHAP Feature Importance per Class - " + self.title, fontsize=20)
        plt.ylabel("Features", fontsize=20)
        plt.xlabel("Classes", fontsize=20)
        plt.tight_layout()

        underscore_text = lambda text: "_".join(text.split())
        plt.savefig(
            underscore_text(f"../results/shap/shap_heatmap_{self.title}.png"),
            dpi=300,
        )
        plt.close()

        return df_shap_top


# ======================================================================
# #### Réduction de dimension : PCoA ####
# ======================================================================

class PCoAHandler:
    """
    PCoA + Random Forest + sélection automatique du nombre de composantes.
    """

    def __init__(
        self,
        n_components_list: list[int],
        metric: str = "cosine",
        n_estimators: int = 200,
        cv_splits: int = 3,
    ):
        self.n_components_list = n_components_list
        self.metric = metric
        self.n_estimators = n_estimators
        self.cv_splits = cv_splits

    def dist_mult(self, X: pd.DataFrame, dist_name: str) -> DistanceMatrix:
        dist = pairwise_distances(X, metric=dist_name)
        dist_matrix = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist_matrix, 0)
        return DistanceMatrix(dist_matrix)

    def exp_var_pcoa(self, df: pd.DataFrame) -> tuple[object, int]:
        met = self.dist_mult(df, self.metric)
        pcoa_met_result = pcoa(met)
        eigenvalues = pcoa_met_result.proportion_explained
        cum_var_explained = np.cumsum(eigenvalues)
        n_index_90 = np.argmax(cum_var_explained >= 0.9)
        return pcoa_met_result, n_index_90

    def choose_best_n_components(
        self,
        X: pd.DataFrame,
        Y: pd.Series | np.ndarray,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Sélectionne le meilleur n_components pour PCoA + RF (via CV).
        """
        RF_mdl = RandomForestClassifier(
            random_state=0,
            n_estimators=self.n_estimators,
        )
        skf = StratifiedKFold(
            n_splits=self.cv_splits,
            random_state=0,
            shuffle=True,
        )

        scoring = {
            "F1_score": "f1_weighted",
            "AUC_ROC": "roc_auc_ovr",
        }

        pcoa_results, _ = self.exp_var_pcoa(X)
        X_pcoa_global = pcoa_results.samples

        best_f1_pcoa = 0.0
        best_auc_pcoa = 0.0
        best_n_c_pcoa: int | None = None

        for n_components in self.n_components_list:
            X_reduced = X_pcoa_global.iloc[:, :n_components]
            cv_results = cross_validate(
                RF_mdl,
                X_reduced,
                Y,
                cv=skf,
                scoring=scoring,
            )

            mean_f1_pcoa = cv_results["test_F1_score"].mean()
            mean_auc_pcoa = cv_results["test_AUC_ROC"].mean()

            if mean_f1_pcoa > best_f1_pcoa:
                best_f1_pcoa = mean_f1_pcoa
                best_n_c_pcoa = n_components
                best_auc_pcoa = mean_auc_pcoa

        if best_n_c_pcoa is None:
            best_n_c_pcoa = self.n_components_list[0]

        explained_variance_pcoa = round(
            float(sum(pcoa_results.proportion_explained[:best_n_c_pcoa])),
            3,
        )

        results = pd.DataFrame(
            [
                [
                    best_n_c_pcoa,
                    explained_variance_pcoa,
                    round(best_f1_pcoa, 3),
                    round(best_auc_pcoa, 3),
                ]
            ],
            columns=["Best NC", "exp var", "Mean F1 Score", "Mean AUC ROC"],
            index=["PCoA"],
        )
        return results, X_pcoa_global


# ======================================================================
# #### Modélisation supervisée de base + clustering ####
# ======================================================================

class SML:
    """
    Boîte à outils ML générique (Random Forest, CV, SVD/PCoA basiques,
    + clustering k-means en non supervisé).
    """

    def __init__(self, n_estimators: int = 200, cv_splits: int = 3):
        self.n_estimators = n_estimators
        self.cv_splits = cv_splits

    def random_forest_MDL(
        self,
        X: pd.DataFrame,
        Y: pd.Series | np.ndarray,
    ) -> tuple[RandomForestClassifier, dict[str, object]]:
        """
        Entraîne un RF simple + métriques sur un split train/test.
        """
        x_train, x_test, y_train, y_test = train_test_split(
            X,
            Y,
            test_size=0.35,
            random_state=0,
            stratify=Y,
            shuffle=True,
        )

        RF_mdl = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=0,
        )
        RF_mdl.fit(x_train, y_train)
        y_pred = RF_mdl.predict(x_test)

        model_results = {
            "F1 Score": round(
                f1_score(y_test, y_pred, average="weighted"),
                3,
            ),
            "Kappa Score": round(
                cohen_kappa_score(y_test, y_pred),
                3,
            ),
            "Recall Score": recall_score(
                y_test,
                y_pred,
                average=None,
            ).tolist(),
        }
        return RF_mdl, model_results

    def choose_bi(
        self,
        X: pd.DataFrame,
        Y: pd.Series | np.ndarray,
    ) -> dict[str, float]:
        """
        Cross-validation pour obtenir F1 moyen & ROC-AUC moyen.
        """
        RF_mdl = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=0,
        )
        scoring = {
            "F1_score": make_scorer(f1_score, average="weighted"),
            "AUC_ROC": "roc_auc_ovr",
        }
        skf = StratifiedKFold(
            n_splits=self.cv_splits,
            random_state=0,
            shuffle=True,
        )
        RF_scores = cross_validate(
            RF_mdl,
            X,
            Y,
            scoring=scoring,
            return_estimator=True,
            cv=skf,
        )

        results = {
            "Mean F1 Score": round(RF_scores["test_F1_score"].mean(), 3),
            "Mean AUC ROC": round(RF_scores["test_AUC_ROC"].mean(), 3),
        }
        return results

    def exp_var_svd(self, data: np.ndarray | pd.DataFrame) -> list[float]:
        """
        Variance expliquée cumulée de la SVD.
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        U, S, Vt = np.linalg.svd(data, full_matrices=False)
        num_sv = np.arange(1, S.size + 1)
        cum_var_explained = [
            np.sum(np.square(S[0:n])) / np.sum(np.square(S)) for n in num_sv
        ]
        return cum_var_explained

    def dist_mult(self, X: pd.DataFrame, dist_name: str) -> DistanceMatrix:
        dist = pairwise_distances(X, metric=dist_name)
        dist_matrix = 0.5 * (dist + dist.T)
        np.fill_diagonal(dist_matrix, 0)
        return DistanceMatrix(dist_matrix)

    def exp_var_pcoa(self, df: pd.DataFrame) -> tuple[object, int]:
        cos = self.dist_mult(df, "cosine")
        pcoa_cos_result = pcoa(cos)
        eigenvalues = pcoa_cos_result.proportion_explained
        cum_var_explained = np.cumsum(eigenvalues)
        n_index_90 = np.argmax(cum_var_explained >= 0.9)
        return pcoa_cos_result, n_index_90

    # ------------------------------------------------------------------
    # Clustering k-means pour les données OTU
    # ------------------------------------------------------------------
    def kmeans_clustering(
        self,
        X: pd.DataFrame,
        k_min: int = 2,
        k_max: int = 6,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """
        Applique un clustering k-means sur X (échantillons x features).

        - Standardise les features.
        - Choisit automatiquement le meilleur nombre de clusters
          entre k_min et k_max via le score de silhouette.
        - Retourne :
            * labels : Series indexée par les échantillons
            * summary : DataFrame avec n_clusters, silhouette_score.
        """
        if k_min < 2:
            k_min = 2
        if k_max <= k_min:
            k_max = k_min + 1

        # Standardisation simple
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X.values)

        best_k = None
        best_score = -1.0

        for k in range(k_min, k_max + 1):
            # pas assez d'échantillons pour ce k
            if X_scaled.shape[0] <= k:
                continue

            km = KMeans(n_clusters=k, random_state=0, n_init=10)
            labels_k = km.fit_predict(X_scaled)
            score_k = silhouette_score(X_scaled, labels_k)

            if score_k > best_score:
                best_score = score_k
                best_k = k

        # Fallback si aucune valeur de k n'a été testée
        if best_k is None:
            best_k = max(2, min(k_max, X_scaled.shape[0] - 1))
            km = KMeans(n_clusters=best_k, random_state=0, n_init=10)
            labels_arr = km.fit_predict(X_scaled)
            best_score = silhouette_score(X_scaled, labels_arr)
        else:
            km = KMeans(n_clusters=best_k, random_state=0, n_init=10)
            labels_arr = km.fit_predict(X_scaled)

        labels = pd.Series(labels_arr, index=X.index, name="cluster")
        summary = pd.DataFrame(
            [[best_k, round(float(best_score), 3)]],
            columns=["n_clusters", "silhouette_score"],
            index=["kmeans"],
        )
        return labels, summary


# ======================================================================
# #### Réduction de dimension : SVD ####
# ======================================================================

class SVDHandler:
    """
    SVD + Random Forest + GridSearchCV pour choisir le meilleur n_components.
    """

    def __init__(
        self,
        n_components_list: list[int],
        n_estimators: int = 200,
        cv_splits: int = 3,
    ):
        self.n_components_list = n_components_list
        self.n_estimators = n_estimators
        self.cv_splits = cv_splits

    def exp_var_svd(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Variance expliquée cumulée pour SVD.
        """
        if isinstance(X, pd.DataFrame):
            X = X.values
        _, S, _ = np.linalg.svd(X, full_matrices=False)
        return np.cumsum(S ** 2) / np.sum(S ** 2)

    def choose_best_n_components(
        self,
        X: pd.DataFrame,
        Y: pd.Series | np.ndarray,
    ) -> pd.DataFrame:
        """
        Sélectionne le meilleur n_components pour SVD + RF via GridSearchCV.
        """
        RF_mdl = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=0,
        )
        scoring = {
            "F1_score": "f1_weighted",
            "AUC_ROC": "roc_auc_ovr",
        }

        svd_pipeline = Pipeline(
            [
                ("svd", TruncatedSVD()),
                ("classifier", RF_mdl),
            ]
        )

        param_grid = {"svd__n_components": self.n_components_list}
        skf = StratifiedKFold(
            n_splits=self.cv_splits,
            shuffle=True,
            random_state=0,
        )

        grid_svd = GridSearchCV(
            svd_pipeline,
            param_grid,
            cv=skf,
            scoring=scoring,
            refit=False,
        )
        grid_svd.fit(X, Y)

        ranks = grid_svd.cv_results_["rank_test_F1_score"]
        idx_best = ranks.argmin()
        best_n_c = int(grid_svd.cv_results_["param_svd__n_components"][idx_best])

        explained_var = round(
            float(self.exp_var_svd(X)[best_n_c]),
            3,
        )
        mean_f1 = float(grid_svd.cv_results_["mean_test_F1_score"].mean())
        mean_auc = float(grid_svd.cv_results_["mean_test_AUC_ROC"].mean())

        results = pd.DataFrame(
            [
                [
                    best_n_c,
                    explained_var,
                    round(mean_f1, 3),
                    round(mean_auc, 3),
                ]
            ],
            columns=["Best NC", "exp var", "Mean F1 Score", "Mean AUC ROC"],
            index=["SVD"],
        )
        return results
