"""Page 6: Model Evaluation & Experiment Results."""

import matplotlib.pyplot as plt
import streamlit as st

from src.utils.file_handler import load_experiment_results

st.title("📊 Model Evaluation")

df = load_experiment_results()
if df is None or df.empty:
    st.info(
        "No dataset evaluation results available. "
        "Download GRID Corpus and train the required models to begin evaluation."
    )
else:
    st.subheader("Experiment Results Table")
    st.dataframe(df, use_container_width=True)

    if {"mode", "noise_condition", "wer", "cer"}.issubset(df.columns):
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            for mode, grp in df.groupby("mode"):
                ax.plot(grp["noise_condition"].astype(str), grp["wer"], marker="o", label=mode)
            ax.set_title("WER vs. Noise Condition")
            ax.set_xlabel("Noise Condition")
            ax.set_ylabel("WER")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            for mode, grp in df.groupby("mode"):
                ax.plot(grp["noise_condition"].astype(str), grp["cer"], marker="o", label=mode)
            ax.set_title("CER vs. Noise Condition")
            ax.set_xlabel("Noise Condition")
            ax.set_ylabel("CER")
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)
