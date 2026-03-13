from __future__ import annotations
import csv
import io
import pandas as pd

SNIFF_BYTES = 65536  # 64 KB pour détecter le séparateur et l'encodage


def _sniff_sep_and_enc(fileobj) -> tuple[str | None, str | None]:
    """
    Essaie de deviner le séparateur à partir d'un petit échantillon.
    Retourne (sep, enc) ou (None, enc) si le séparateur n'est pas clair.
    """
    pos = fileobj.tell()
    head_bytes = fileobj.read(SNIFF_BYTES)
    fileobj.seek(pos)

    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            head = head_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
        # Tentative de détection du séparateur
        try:
            dialect = csv.Sniffer().sniff(head, delimiters=[",", "\t", ";", "|"])
            return dialect.delimiter, enc
        except csv.Error:
            return None, enc  # enc ok, sep incertain
    return None, None


def _optimize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast mémoire simple + 'category' pour objets peu variés."""
    # entiers
    for c in df.select_dtypes(include=["int64", "int32"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="integer")
    # floats
    for c in df.select_dtypes(include=["float64"]).columns:
        df[c] = pd.to_numeric(df[c], downcast="float")
    # objets -> numériques si possible, sinon category
    for c in df.select_dtypes(include=["object"]).columns:
        as_num = pd.to_numeric(df[c], errors="ignore")
        if as_num.dtype != "object":
            df[c] = as_num
        else:
            n = len(df[c])
            if n:
                uniq_ratio = df[c].nunique(dropna=False) / n
                if uniq_ratio < 0.5:
                    df[c] = df[c].astype("category")
    return df


def _read_stream(uploaded_file) -> pd.DataFrame:
    """
    Lecture robuste d’un UploadedFile Streamlit ou fichier local.
    Gère automatiquement les fichiers Parquet ou texte (CSV, TSV, TXT).
    """
    # --- 0) Détection Parquet ---
    if hasattr(uploaded_file, "name") and uploaded_file.name.lower().endswith(".parquet"):
        uploaded_file.seek(0)
        try:
            return _optimize_df(pd.read_parquet(uploaded_file))
        except Exception:
            raise ValueError("❌ Échec lecture Parquet")

    # --- 1) Lecture texte classique ---
    sep, enc = _sniff_sep_and_enc(uploaded_file)
    uploaded_file.seek(0)

    # 1) Cas simple : séparateur connu → moteur C
    if sep is not None:
        try:
            return _optimize_df(pd.read_csv(
                uploaded_file,
                sep=sep,
                engine="c",
                encoding=enc or "utf-8",
                low_memory=True,
                memory_map=True,
                on_bad_lines="skip",
            ))
        except Exception:
            uploaded_file.seek(0)

    # 2) Auto-détection (moteur Python)
    try:
        uploaded_file.seek(0)
        return _optimize_df(pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
            encoding=enc or "utf-8",
            on_bad_lines="skip",
        ))
    except Exception:
        # 3) Fallback encodage latin-1
        try:
            uploaded_file.seek(0)
            return _optimize_df(pd.read_csv(
                uploaded_file,
                sep=None,
                engine="python",
                encoding="latin-1",
                on_bad_lines="skip",
            ))
        except Exception:
            # 4) Dernier recours : tabulation + latin-1
            uploaded_file.seek(0)
            return _optimize_df(pd.read_csv(
                uploaded_file,
                sep="\t",
                engine="python",
                encoding="latin-1",
                on_bad_lines="skip",
            ))


def read_uploaded_stream(uploaded_file) -> pd.DataFrame:
    return _read_stream(uploaded_file)


def read_from_path(path: str) -> pd.DataFrame:
    with open(path, "rb") as fh:
        # on passe par la même logique
        return _read_stream(fh)


# Aliases pour compatibilité avec le code existant
load_metadata = read_uploaded_stream
load_otu = read_uploaded_stream






