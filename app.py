from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Airbnb Prediction Dashboard",
    layout="wide"
)

st.title("Airbnb Prediction Dashboard")

st.markdown(
    "Анализ и сравнение предсказаний стоимости жилья Airbnb."
)

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


@st.cache_data
def read_predictions(source):
    df = pd.read_csv(source)

    if "prediction" not in df.columns:
        raise ValueError("В CSV отсутствует столбец prediction")

    df["prediction"] = pd.to_numeric(
        df["prediction"], errors="coerce"
    )

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["prediction"])

    if df.empty:
        raise ValueError("В файле нет корректных предсказаний")

    return df


st.sidebar.header("Загрузка данных")

baseline_file = st.sidebar.file_uploader(
    "Базовая выборка (Baseline)",
    type=["csv"],
    key="baseline"
)

current_file = st.sidebar.file_uploader(
    "Новая выборка (Current)",
    type=["csv"],
    key="current"
)

try:
    baseline = read_predictions(
        baseline_file if baseline_file is not None
        else EXAMPLES_DIR / "baseline_predictions.csv"
    )

    current = read_predictions(
        current_file if current_file is not None
        else EXAMPLES_DIR / "current_predictions.csv"
    )

except Exception as error:
    st.error(f"Ошибка загрузки данных: {error}")
    st.stop()


if baseline_file is None or current_file is None:
    st.caption(
        "Для незагруженных выборок используются "
        "готовые демонстрационные CSV."
    )


st.header("Основные показатели")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Объектов Baseline",
    f"{len(baseline):,}".replace(",", " ")
)

col2.metric(
    "Объектов Current",
    f"{len(current):,}".replace(",", " ")
)

baseline_mean = baseline["prediction"].mean()
current_mean = current["prediction"].mean()

baseline_median = baseline["prediction"].median()
current_median = current["prediction"].median()

col3.metric(
    "Среднее Current",
    f"{current_mean:.2f}"
)

col4.metric(
    "Медиана Current",
    f"{current_median:.2f}"
)


st.subheader("Сравнение статистик")

statistics = pd.DataFrame({
    "Baseline": baseline["prediction"].describe(),
    "Current": current["prediction"].describe()
})

statistics["Разница"] = (
    statistics["Current"] - statistics["Baseline"]
)

st.dataframe(statistics.round(2))


import altair as alt


st.header("Распределение предсказаний")

combined = pd.concat([
    baseline.assign(sample="Baseline"),
    current.assign(sample="Current")
], ignore_index=True)

show_full = st.checkbox(
    "Показать полный диапазон предсказаний",
    value=False
)

if show_full:
    plot_data = combined.copy()
else:
    upper_limit = combined["prediction"].quantile(0.99)

    plot_data = combined[
        combined["prediction"] <= upper_limit
    ].copy()

    st.caption(
        f"На графиках показаны значения до 99-го "
        f"перцентиля ({upper_limit:.2f}). "
        "Основные статистики рассчитаны по всем данным."
    )

plot_data["weight"] = (
    1 / plot_data.groupby("sample")["prediction"].transform("size")
)


st.subheader("Гистограмма распределения")

histogram = alt.Chart(plot_data).mark_bar(
    opacity=0.5
).encode(
    x=alt.X(
        "prediction:Q",
        bin=alt.Bin(maxbins=40),
        title="Предсказанная стоимость"
    ),
    y=alt.Y(
        "sum(weight):Q",
        title="Доля объектов",
        axis=alt.Axis(format="%"),
        stack=None
    ),
    color=alt.Color(
        "sample:N",
        title="Выборка",
        scale=alt.Scale(
            domain=["Baseline", "Current"],
            range=["#2563EB", "#F59E0B"]
        )
    )
).properties(
    height=350
)

st.altair_chart(histogram, width="stretch")


st.subheader("Сравнение разброса предсказаний")

boxplot = alt.Chart(plot_data).mark_boxplot(
    extent=1.5,
    size=50
).encode(
    x=alt.X(
        "sample:N",
        title="Выборка"
    ),
    y=alt.Y(
        "prediction:Q",
        title="Предсказанная стоимость"
    ),
    color=alt.Color(
        "sample:N",
        scale=alt.Scale(
            domain=["Baseline", "Current"],
            range=["#2563EB", "#F59E0B"]
        ),
        legend=None
    )
).properties(
    height=350
)

st.altair_chart(boxplot, width="stretch")
