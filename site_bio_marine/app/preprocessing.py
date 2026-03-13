from app.packages import st, pd
from sklearn.preprocessing import StandardScaler
from app.packages import show_df_safely

import numpy as np, gc

ROW_CHUNK   = 50_000
PREVIEW_N   = 1_000
MEM_LIMIT   = 800 * 1024**2


def _mem_bytes(df: pd.DataFrame) -> int:
    try:
        return int(df.memory_usage(deep=True).sum())
    except Exception:
        return 0


def _to_numeric_inplace(df: pd.DataFrame):
    for c in df.columns:
        s = df[c]
        if s.dtype.kind not in "iufc":
            df[c] = pd.to_numeric(s, errors="coerce")


def _normalize_rows_inplace(df: pd.DataFrame):
    num_cols = df.select_dtypes(include="number").columns
    if len(num_cols) == 0:
        return
    n = len(df)
    for i in range(0, n, ROW_CHUNK):
        sl = slice(i, min(i + ROW_CHUNK, n))
        block = df.loc[df.index[sl], num_cols]
        sums = block.sum(axis=1).replace(0, 1)
        df.loc[df.index[sl], num_cols] = (block.T / sums.values).T
        del block, sums
        gc.collect()


def _standardize_inplace(df: pd.DataFrame):
    num_cols = df.select_dtypes(include="number").columns
    for c in num_cols:
        arr = df[c].to_numpy(copy=False)
        if np.isnan(arr).any():
            np.nan_to_num(arr, copy=False)
        m  = float(arr.mean())
        sd = float(arr.std(ddof=0))
        if sd == 0:
            continue
        arr -= m
        arr /= sd
        df[c] = arr


def _filter_df(df: pd.DataFrame, col: str, op: str, val: str) -> pd.DataFrame:
    s = df[col]
    if op == "contient":
        mask = s.astype(str).str.contains(val, na=False)
    else:
        try:
            rhs = pd.Series([val]).astype(s.dtype, copy=False).iat[0]
        except Exception:
            rhs = val
        if   op == "==": mask = s == rhs
        elif op == "!=": mask = s != rhs
        elif op == ">":  mask = s >  rhs
        elif op == "<":  mask = s <  rhs
        elif op == ">=": mask = s >= rhs
        elif op == "<=": mask = s <= rhs
        else:            mask = pd.Series(True, index=df.index)
    return df.loc[mask]


def data_cleaning_interface(label, original_df):
    show_preprocessing = st.checkbox(
        f"🔍 Afficher le prétraitement interactif - {label}",
        key=f"{label}_show_preprocessing"
    )
    if not show_preprocessing:
        return original_df

    st.markdown(f"### ⚙️ Prétraitement interactif - {label}")

    # Session state
    if f"{label}_df" not in st.session_state:
        st.session_state[f"{label}_df"] = original_df.copy()
    if f"{label}_etapes" not in st.session_state:
        st.session_state[f"{label}_etapes"] = []
    if f"{label}_history" not in st.session_state:
        st.session_state[f"{label}_history"] = []
    if f"{label}_ops" not in st.session_state:
        st.session_state[f"{label}_ops"] = []

    df      = st.session_state[f"{label}_df"]
    etapes  = st.session_state[f"{label}_etapes"]
    history = st.session_state[f"{label}_history"]
    ops     = st.session_state[f"{label}_ops"]

    big_df = _mem_bytes(df) >= MEM_LIMIT or (df.shape[0] * max(1, df.shape[1]) > 15_000_000)
    if big_df:
        st.info("🛡️ **Mode Anti-Crash** : Seul l’aperçu est tronqué, "
                "mais les opérations utilisent 100% des données.")

    # Reset
    if st.button("♻️ Réinitialiser toutes les étapes", key=f"{label}_reset"):
        st.session_state[f"{label}_df"]      = original_df.copy()
        st.session_state[f"{label}_etapes"]  = []
        st.session_state[f"{label}_history"] = []
        st.session_state[f"{label}_ops"]     = []
        gc.collect()
        st.rerun()

    # Index colonne/ligne
    with st.expander("🔧 Définir un index (colonne ou ligne)"):
        option = st.radio("Type d'index", ["Colonne", "Ligne"], key=f"{label}_index_type")
        if option == "Colonne":
            col_index = st.selectbox("Choisir colonne", df.columns, key=f"{label}_index_col")
            if st.button("Appliquer index colonne", key=f"{label}_index_btn"):
                df = df.set_index(col_index)
                ops.append(("set_index_col", col_index))
                etapes.append("Index colonne défini")
                history.append(df.head(PREVIEW_N))
                st.session_state[f"{label}_df"] = df
                st.rerun()
        else:
            row_index = st.selectbox("Choisir ligne", df.index.astype(str), key=f"{label}_index_row")
            if st.button("Appliquer index ligne", key=f"{label}_index_row_btn"):
                df.columns = df.iloc[df.index.get_loc(row_index)]
                df = df.drop(index=row_index)
                ops.append(("set_index_row", row_index))
                etapes.append("Index ligne défini")
                history.append(df.head(PREVIEW_N))
                st.session_state[f"{label}_df"] = df
                st.rerun()

    # --- TRANSPOSITION (désormais TOUJOURS autorisée) ---
    with st.expander("🔄 Transposer les données"):
        if st.button("Transposer", key=f"{label}_transpose_btn"):
            try:
                df = df.transpose()
                ops.append(("transpose", None))
                etapes.append("Transposition")
                history.append(df.head(PREVIEW_N))
                st.session_state[f"{label}_df"] = df
            except MemoryError:
                st.error("Transposition impossible (mémoire insuffisante).")
            st.rerun()

    # Drop colonnes
    with st.expander("🗑️ Supprimer des colonnes spécifiques"):
        cols_to_remove = st.multiselect("Colonnes", df.columns, key=f"{label}_drop_cols")
        if st.button("Supprimer colonnes", key=f"{label}_drop_cols_btn"):
            df = df.drop(columns=cols_to_remove, errors="ignore")
            ops.append(("drop_cols", list(cols_to_remove)))
            etapes.append("Colonnes supprimées")
            history.append(df.head(PREVIEW_N))
            st.session_state[f"{label}_df"] = df
            st.rerun()

    # Drop lignes
    with st.expander("🗑️ Supprimer des lignes spécifiques"):
        rows_to_remove = st.multiselect("Index à supprimer", df.index.astype(str), key=f"{label}_drop_rows")
        if st.button("Supprimer lignes", key=f"{label}_drop_rows_btn"):
            df = df.drop(index=rows_to_remove, errors="ignore")
            ops.append(("drop_rows", list(rows_to_remove)))
            etapes.append("Lignes supprimées")
            history.append(df.head(PREVIEW_N))
            st.session_state[f"{label}_df"] = df
            st.rerun()

    # Drop NA colonnes
    with st.expander("🧹 Supprimer colonnes avec NA"):
        if st.button("Supprimer colonnes NA", key=f"{label}_dropna_col"):
            df = df.dropna(axis=1)
            ops.append(("dropna_cols", None))
            etapes.append("Colonnes NA supprimées")
            history.append(df.head(PREVIEW_N))
            st.session_state[f"{label}_df"] = df
            st.rerun()

    # Drop NA lignes
    with st.expander("🧹 Supprimer lignes avec NA"):
        if st.button("Supprimer lignes NA", key=f"{label}_dropna_row"):
            df = df.dropna(axis=0)
            ops.append(("dropna_rows", None))
            etapes.append("Lignes NA supprimées")
            history.append(df.head(PREVIEW_N))
            st.session_state[f"{label}_df"] = df
            st.rerun()

    # Conversion numérique
    with st.expander("🔢 Conversion en numériques"):
        if st.button("Convertir colonnes", key=f"{label}_to_numeric"):
            try:
                _to_numeric_inplace(df)
                ops.append(("to_numeric", None))
                etapes.append("Conversion numérique")
                history.append(df.head(PREVIEW_N))
                st.session_state[f"{label}_df"] = df
            except MemoryError:
                st.error("Mémoire insuffisante.")
            st.rerun()

    # Filtrage
    with st.expander("🔍 Filtrage des données"):
        filter_col = st.selectbox("Colonne", df.columns, key=f"{label}_filter_col")
        operator   = st.selectbox("Opérateur", ["==", "!=", ">", "<", ">=", "<=", "contient"], key=f"{label}_filter_op")
        value      = st.text_input("Valeur", key=f"{label}_filter_val")
        if st.button("Filtrer", key=f"{label}_filter_btn"):
            try:
                df = _filter_df(df, filter_col, operator, value)
                ops.append(("filter", (filter_col, operator, value)))
                etapes.append(f"Filtre: {filter_col} {operator} {value}")
                history.append(df.head(PREVIEW_N))
                st.session_state[f"{label}_df"] = df
                st.rerun()
            except Exception as e:
                st.error(f"Erreur : {e}")

    # Normalisation / Standardisation
    with st.expander("⚙️ Normalisation & Standardisation"):
        normalize   = st.checkbox("Normaliser", key=f"{label}_normalize")
        standardize = st.checkbox("Standardiser (Z-score)", key=f"{label}_standardize")
        if st.button("Appliquer", key=f"{label}_normstd_btn"):
            try:
                if normalize:
                    _normalize_rows_inplace(df)
                    ops.append(("normalize", None))
                    etapes.append("Normalisation")
                    history.append(df.head(PREVIEW_N))

                if standardize:
                    _standardize_inplace(df)
                    ops.append(("standardize", None))
                    etapes.append("Standardisation Z-score")
                    history.append(df.head(PREVIEW_N))

                st.session_state[f"{label}_df"] = df
                st.success("Transformations appliquées.")
            except MemoryError:
                st.error("Mémoire insuffisante.")
            st.rerun()

    # Renommage
    with st.expander("🔤 Renommer éléments"):
        choix_type = st.radio(
            "Type",
            ["Renommer une colonne", "Renommer une ligne", "Renommer l’index"],
            key=f"{label}_rename_type"
        )

        if choix_type == "Renommer une colonne":
            col_choisie = st.selectbox("Colonne", df.columns, key=f"{label}_rename_col_select")
            nouveau_nom = st.text_input("Nouveau nom", key=f"{label}_rename_col_input")

            if st.button("Renommer colonne", key=f"{label}_rename_col_btn"):
                if not nouveau_nom or nouveau_nom in df.columns:
                    st.error("Nom invalide.")
                else:
                    df = df.rename(columns={col_choisie: nouveau_nom})
                    ops.append(("rename_col", (col_choisie, nouveau_nom)))
                    etapes.append(f"Colonne renommée → {nouveau_nom}")
                    history.append(df.head(PREVIEW_N))
                    st.session_state[f"{label}_df"] = df
                    st.rerun()

        elif choix_type == "Renommer une ligne":
            ligne_choisie = st.selectbox("Index", df.index.astype(str), key=f"{label}_rename_row_select")
            nouveau_nom   = st.text_input("Nouveau nom", key=f"{label}_rename_row_input")

            if st.button("Renommer ligne", key=f"{label}_rename_row_btn"):
                if not nouveau_nom or nouveau_nom in df.index.astype(str):
                    st.error("Nom invalide.")
                else:
                    df = df.rename(index={ligne_choisie: nouveau_nom})
                    ops.append(("rename_row", (ligne_choisie, nouveau_nom)))
                    etapes.append(f"Ligne renommée → {nouveau_nom}")
                    history.append(df.head(PREVIEW_N))
                    st.session_state[f"{label}_df"] = df
                    st.rerun()

        else:
            ancien_nom = df.index.name or ""
            nouveau_idx_name = st.text_input("Nom d’index", value=ancien_nom, key=f"{label}_index_name_input")
            if st.button("Renommer index", key=f"{label}_index_name_btn"):
                df.index.name = nouveau_idx_name or None
                ops.append(("rename_index_name", nouveau_idx_name))
                etapes.append(f"Index renommé → {nouveau_idx_name}")
                history.append(df.head(PREVIEW_N))
                st.session_state[f"{label}_df"] = df
                st.rerun()

    # Conversion virgule → point
    with st.expander("🔢 Remplacer virgules par points (conversion float)"):
        comma_cols = [
            c for c in df.columns
            if df[c].astype(str).str.contains(",", regex=False).any()
        ]
        cols_to_fix = st.multiselect("Colonnes", comma_cols, key=f"{label}_comma_cols")
        if st.button("Convertir", key=f"{label}_convert_commas"):
            for col in cols_to_fix:
                df[col] = (
                    df[col].astype(str)
                           .str.replace(",", ".", regex=False)
                           .pipe(pd.to_numeric, errors="coerce")
                )
            ops.append(("comma_to_dot", list(cols_to_fix)))
            etapes.append("Conversion virgules → points")
            history.append(df.head(PREVIEW_N))
            st.session_state[f"{label}_df"] = df
            st.rerun()
            
    # Historique
    if etapes:
        with st.container():
            st.markdown(
                """
                <div style='padding:0.5em; background-color:rgba(108,99,255,0.1);
                            border-left:4px solid #6c63ff; margin-bottom:1em;'>
                  <strong style='color:#6c63ff;'>🧬 Historique des étapes :</strong>
                </div>
                """,
                unsafe_allow_html=True
            )
            for i, step in enumerate(etapes):
                with st.expander(f"✅ {step}"):
                    try:
                        show_df_safely(history[i])
                    except Exception as e:
                        st.error(f"Aperçu indisponible : {e}")

                    if st.button(f"❌ Annuler '{step}'", key=f"{label}_undo_{i}"):
                        del etapes[i]; del history[i]; del ops[i]
                        df_rebuilt = original_df.copy()

                        # Re-appliquer les opérations
                        for kind, payload in ops:
                            if kind == "set_index_col":
                                df_rebuilt = df_rebuilt.set_index(payload)
                            elif kind == "set_index_row":
                                rid = payload
                                df_rebuilt.columns = df_rebuilt.iloc[df_rebuilt.index.get_loc(rid)]
                                df_rebuilt = df_rebuilt.drop(index=rid)
                            elif kind == "transpose":
                                df_rebuilt = df_rebuilt.transpose()
                            elif kind == "drop_cols":
                                df_rebuilt = df_rebuilt.drop(columns=payload, errors="ignore")
                            elif kind == "drop_rows":
                                df_rebuilt = df_rebuilt.drop(index=payload, errors="ignore")
                            elif kind == "dropna_cols":
                                df_rebuilt = df_rebuilt.dropna(axis=1)
                            elif kind == "dropna_rows":
                                df_rebuilt = df_rebuilt.dropna(axis=0)
                            elif kind == "to_numeric":
                                _to_numeric_inplace(df_rebuilt)
                            elif kind == "filter":
                                c, o, v = payload
                                df_rebuilt = _filter_df(df_rebuilt, c, o, v)
                            elif kind == "normalize":
                                _normalize_rows_inplace(df_rebuilt)
                            elif kind == "standardize":
                                _standardize_inplace(df_rebuilt)
                            elif kind == "rename_col":
                                old, new = payload
                                df_rebuilt = df_rebuilt.rename(columns={old: new})
                            elif kind == "rename_row":
                                old, new = payload
                                df_rebuilt = df_rebuilt.rename(index={old: new})
                            elif kind == "rename_index_name":
                                df_rebuilt.index.name = payload or None
                            elif kind == "comma_to_dot":
                                for c in payload:
                                    df_rebuilt[c] = (
                                        df_rebuilt[c].astype(str)
                                                     .str.replace(",", ".", regex=False)
                                                     .pipe(pd.to_numeric, errors="coerce")
                                    )
                        st.session_state[f"{label}_df"] = df_rebuilt
                        gc.collect()
                        st.rerun()

    # Export
    if etapes:
        with st.expander("📂 Exporter les données"):
            file_format = st.selectbox(
                "Format",
                ["CSV", "TSV", "TXT"],
                key=f"{label}_export_format"
            )

            if st.button("📅 Télécharger", key=f"{label}_download_btn"):
                out = st.session_state[f"{label}_df"]

                if file_format == "CSV":
                    mime = "text/csv"; content = out.to_csv().encode("utf-8"); file_ext = "csv"
                elif file_format == "TSV":
                    mime = "text/tsv"; content = out.to_csv(sep="\t").encode("utf-8"); file_ext = "tsv"
                else:
                    mime = "text/plain"; content = out.to_csv(sep="\t", index=True).encode("utf-8"); file_ext = "txt"

                st.download_button(
                    label=f"📄 Télécharger {file_ext.upper()}",
                    data=content,
                    file_name=f"{label}_nettoye.{file_ext}",
                    mime=mime
                )

    return st.session_state[f"{label}_df"]
