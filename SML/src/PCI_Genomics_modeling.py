import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, cohen_kappa_score, recall_score

# Répertoire racine du projet (deux niveaux au-dessus de ce fichier)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_FI_DIR = _PROJECT_ROOT / "results" / "FI"
RESULTS_SHAP_DIR = _PROJECT_ROOT / "results" / "shap"
RESULTS_FI_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_SHAP_DIR.mkdir(parents=True, exist_ok=True)

class ModelTrainer:
    """
    Trains a Random Forest classifier and produces feature importance
    visualizations using both model-based and SHAP explanations.
    """

    def __init__(self, X, y, title=""):
        self.X = X
        self.y = y
        self.title = title

    def train_random_forest(self):
        """Train RF on a 65/35 stratified split. Returns (model, performance dict)."""
        X_train, X_test, y_train, y_test = train_test_split(
            self.X, self.y, test_size=0.35, random_state=0, stratify=self.y, shuffle=True
        )

        rf_model = RandomForestClassifier(n_estimators=200, random_state=0)
        rf_model.fit(X_train, y_train)
        y_pred = rf_model.predict(X_test)

        performance = {
            "F1 Score": round(f1_score(y_test, y_pred, average='weighted'), 3),
            "Kappa Score": round(cohen_kappa_score(y_test, y_pred), 3),
            "Recall Score": recall_score(y_test, y_pred, average=None).tolist()
        }

        self.mdl_importance(
            rf_model.feature_importances_, self.X.columns,
            "Feature Importance ( Random Forest function ) " + self.title
        )
        return rf_model, performance

    def mdl_importance(self, importances, feature_names, title):
        """Bar chart of the top-20 feature importances, saved to results/FI/."""
        importance_df = (
            pd.DataFrame({'Feature': feature_names, 'Importance': importances})
            .sort_values(by='Importance', ascending=False)
            .head(20)
        )

        plt.figure(figsize=(18, 12))
        plt.title(title, fontsize=25)
        bars = plt.bar(importance_df['Feature'], importance_df['Importance'], color='skyblue')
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
                f'{yval:.2f}',
                va='bottom', ha='center', fontsize=8
            )

        plt.savefig(RESULTS_FI_DIR / f"{'_'.join(title.split())}.png", dpi=300, bbox_inches='tight')
        plt.close()

    def explain_with_shap(self, rf_model, X):
        """Compute SHAP values, plot top-5 feature heatmap, save to results/shap/."""
        explainer = shap.Explainer(rf_model)
        shap_values = explainer(X)
        shap_importance = np.abs(shap_values.values).mean(axis=0).mean(axis=1)

        self.mdl_importance(shap_importance, X.columns, "Feature Importance ( SHAP ) " + self.title)

        mean_shap_per_class = np.abs(shap_values.values).mean(axis=0)
        df_shap = pd.DataFrame(
            mean_shap_per_class,
            index=X.columns,
            columns=[f"Class_{i+2}" for i in range(mean_shap_per_class.shape[1])]
        )

        top_features = df_shap.abs().mean(axis=1).sort_values(ascending=False).head(5).index
        df_shap_top = df_shap.loc[top_features]

        plt.figure(figsize=(12, max(6, 0.3 * len(top_features))))
        sns.heatmap(df_shap_top, annot=True, fmt=".2f", cmap="coolwarm", cbar_kws={'label': 'Mean |SHAP|'})
        plt.title("SHAP Feature Importance per Class - " + self.title, fontsize=20)
        plt.ylabel("Features", fontsize=20)
        plt.xlabel("Classes", fontsize=20)
        plt.tight_layout()

        safe_title = "_".join(self.title.split())
        plt.savefig(RESULTS_SHAP_DIR / f"shap_heatmap_{safe_title}.png", dpi=300)
        plt.close()

        return df_shap_top
