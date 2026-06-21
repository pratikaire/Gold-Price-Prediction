import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Gold Price Prediction",
    page_icon="🏆",
    layout="wide"
)

df = pd.read_csv("gld_price_data.csv")


model = pickle.load(open("gold_model.pkl", "rb"))


st.sidebar.title("🏆 Gold Price Predictor")

menu = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset",
        "Analysis",
        "Prediction",
        "About"
    ]
)


if menu == "Home":

    st.title("🏆 Gold Price Prediction System")

    st.markdown("""
    ### Machine Learning Project

    Predict Gold Prices using:

    - SPX (Stock Market Index)
    - USO (Oil Price)
    - SLV (Silver Price)
    - EUR/USD Exchange Rate

    Built using:

    - Python
    - Pandas
    - Scikit-Learn
    - Streamlit
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", len(df))
    col2.metric("Columns", len(df.columns))
    col3.metric("Model", "Random Forest")


elif menu == "Dataset":

    st.title("📊 Dataset Overview")

    st.subheader("Dataset Shape")

    st.write(df.shape)

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.subheader("Missing Values")

    st.write(df.isnull().sum())


elif menu == "Analysis":

    st.title("📈 Data Analysis")

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10,6))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Gold Price Trend")

    fig2, ax2 = plt.subplots(figsize=(12,5))

    ax2.plot(df["GLD"])

    ax2.set_title("Gold Price Over Time")

    st.pyplot(fig2)


elif menu == "Prediction":

    st.title("🤖 Gold Price Prediction")

    col1, col2 = st.columns(2)

    with col1:
        spx = st.number_input(
            "SPX",
            min_value=0.0,
            value=1200.0
        )

        uso = st.number_input(
            "USO",
            min_value=0.0,
            value=50.0
        )

    with col2:
        slv = st.number_input(
            "SLV",
            min_value=0.0,
            value=20.0
        )

        eur = st.number_input(
            "EUR/USD",
            min_value=0.0,
            value=1.20
        )

    if st.button("Predict Gold Price"):

        input_data = np.array([
            [spx, uso, slv, eur]
        ])

        prediction = model.predict(input_data)

        st.success(
            f"Predicted Gold Price: ${prediction[0]:.2f}"
        )

        st.subheader("Input Summary")

        st.write({
            "SPX": spx,
            "USO": uso,
            "SLV": slv,
            "EUR/USD": eur
        })


elif menu == "About":

    st.title("👨‍💻 About Project")

    st.markdown("""
    ## Gold Price Prediction

    This Machine Learning project predicts
    gold prices using financial indicators.

    ### Features

    ✅ Data Cleaning

    ✅ Exploratory Data Analysis

    ✅ Random Forest Regression

    ✅ Streamlit Deployment

    ### Developed By

    **Pratik Aire**

    B.Sc IT

    Skills:
    - Python
    - Machine Learning
    - SQL
    - Flask
    - Streamlit
    - Data Analysis
    """)