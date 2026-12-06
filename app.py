import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


st.set_page_config(
    page_title="Car Price Prediction",
    layout="wide"
)

with open("model.pickle", "rb") as f:
    artifacts = pickle.load(f)

model = artifacts["model"]
ohe = artifacts["encoder"]
features = artifacts["categorical_features"]
feature_names = artifacts["feature_names"]

#повторяем препроцессинг из ноутбука
def preprocess(X):
    X = X.copy()
    X = X.drop(columns="selling_price", errors="ignore")

    X["name"] = X["name"].str.split().str[:3].str.join(" ")

    encoded = pd.DataFrame(
        ohe.transform(X[features]),
        columns=ohe.get_feature_names_out(features),
        index=X.index
    )

    X = pd.concat(
        [X.drop(columns=features), encoded],
        axis=1
    )

    age = (2026 - X["year"]).clip(lower=0)

    X["km_per_year"] = X["km_driven"] / (age + 1)
    X["age_km_interaction"] = age * X["km_driven"]
    X["km_driven"] = np.log1p(X["km_driven"])

    return X[feature_names]


st.title("Прогноз стоимости автомобиля")

tab_eda, tab_pred, tab_coef = st.tabs([
    "EDA",
    "Предсказания",
    "Коэффициенты модели"
])

with tab_eda:
    st.header("Разведочный анализ данных")

    df = pd.read_csv("train.csv")

    st.dataframe(df.head(10))

    col1, col2 = st.columns(2)

    #гпт 
    with col1:
        fig, ax = plt.subplots()
        sns.histplot(df["selling_price"], kde=True, ax=ax)
        ax.set_title("Распределение стоимости")
        st.pyplot(fig)
        plt.close(fig)

    #гпт
    with col2:
        fig, ax = plt.subplots()
        sns.histplot(df["km_driven"], kde=True, ax=ax)
        ax.set_title("Распределение пробега")
        st.pyplot(fig)
        plt.close(fig)

    col1, col2 = st.columns(2)

    #гпт
    with col1:
        fig, ax = plt.subplots()
        sns.scatterplot(
            data=df,
            x="year",
            y="selling_price",
            alpha=0.4,
            ax=ax
        )
        ax.set_title("Стоимость и год выпуска")
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        fig, ax = plt.subplots()
        sns.boxplot(
            data=df,
            x="transmission",
            y="selling_price",
            showfliers=False,
            ax=ax
        )
        ax.set_title("Стоимость по типу КПП")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Корреляционная матрица Спирмена")

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.heatmap(
        df.select_dtypes(include="number").corr(method="spearman"),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)


with tab_pred:
    st.header("Предсказание стоимости автомобиля")

    mode = st.radio(
        "Способ ввода данных",
        ["Ручной ввод", "Загрузка CSV"],
        horizontal=True
    )

    if mode == "Ручной ввод":
        with st.form("car_features"):
            col1, col2, col3 = st.columns(3)

            with col1:
                name = st.text_input("Название автомобиля", "Maruti Swift Dzire")
                year = st.number_input("Год выпуска", 1980, 2026, 2015)
                km_driven = st.number_input("Пробег (км)", min_value=0, value=50000)
                fuel = st.selectbox("Тип топлива", df["fuel"].unique())
                seller_type = st.selectbox("Тип продавца", df["seller_type"].unique())

            with col2:
                transmission = st.selectbox("Тип КПП", df["transmission"].unique())
                owner = st.selectbox("Владелец", df["owner"].unique())
                mileage = st.number_input("Экономичность (км/л)", min_value=0.0, value=20.0)
                engine = st.number_input("Объём двигателя (см³)", min_value=1, value=1500)

            with col3:
                max_power = st.number_input("Мощность (л.с.)", min_value=0.0, value=100.0)
                torque = st.number_input("Крутящий момент (Н·м)", min_value=0.0, value=150.0)
                max_torque_rpm = st.number_input("Обороты максимального момента", min_value=0, value=2500)
                seats = st.selectbox("Количество мест", sorted(df["seats"].unique()))

            submitted = st.form_submit_button("Предсказать стоимость")

        if submitted:
            data = pd.DataFrame([{
                "name": name,
                "year": year,
                "km_driven": km_driven,
                "fuel": fuel,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage,
                "engine": engine,
                "max_power": max_power,
                "torque": torque,
                "max_torque_rpm": max_torque_rpm,
                "seats": seats
            }])

            try:
                X = preprocess(data)
                prediction = model.predict(X)[0]

                st.metric(
                    "Прогнозируемая стоимость",
                    f"{prediction:,.2f}"
                )

            except Exception as e:
                st.error(f"Ошибка предсказания: {e}")

    else:
        uploaded_file = st.file_uploader(
            "Загрузите CSV-файл",
            type=["csv"]
        )

        if uploaded_file is not None:
            data = pd.read_csv(uploaded_file)

            st.dataframe(data)

            if st.button("Получить предсказания"):
                try:
                    X = preprocess(data)

                    result = data.copy()
                    result["predicted_price"] = model.predict(X)

                    st.dataframe(result)

                    st.download_button(
                        label="Скачать предсказания",
                        data=result.to_csv(index=False),
                        file_name="predictions.csv",
                        mime="text/csv"
                    )

                except Exception as e:
                    st.error(f"Ошибка предсказания: {e}")


with tab_coef:
    st.header("Коэффициенты Ridge Regression")

    coefficients = pd.DataFrame({
        "feature": feature_names,
        "coefficient": model.coef_
    })

    coefficients["abs_coefficient"] = coefficients["coefficient"].abs()

    coefficients = coefficients.sort_values(
        "abs_coefficient",
        ascending=False
    )

    top_n = st.slider(
        "Количество отображаемых признаков",
        min_value=5,
        max_value=50,
        value=20
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    sns.barplot(
        data=coefficients.head(top_n),
        x="coefficient",
        y="feature",
        ax=ax
    )

    ax.axvline(0, color="black")
    ax.set_title("Наибольшие по модулю коэффициенты")

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(coefficients)

    st.caption(
        "Поскольку признаки не стандартизированы, "
        "величина коэффициентов не является прямой "
        "оценкой важности признаков."
    )