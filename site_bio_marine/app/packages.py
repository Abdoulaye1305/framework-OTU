import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

MAX_PREVIEW = 1000
def show_df_safely(df):
    n = len(df)
    st.dataframe(df.head(MAX_PREVIEW), use_container_width=True)
    if n > MAX_PREVIEW:
        st.caption(
            f"Affichage tronqué à {MAX_PREVIEW} lignes (total = {n:,}). "
            "Le jeu complet est bien chargé pour les analyses."
        )
        
