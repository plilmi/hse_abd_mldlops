import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Inference Results Monitor",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Анализ результатов инференса")
st.write(
    "Загрузите базовую и новую выборки предсказаний, "
    "чтобы сравнить их распределения и статистики."
)

@st.cache_data
def load_csv(file):
    return pd.read_csv(file)


def get_numeric_columns(df):
    return df.select_dtypes(include=np.number).columns.tolist()


def get_prediction_values(df, column):
    values = pd.to_numeric(df[column], errors="coerce")
    return values.replace([np.inf, -np.inf], np.nan).dropna()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Базовая выборка")
    baseline_file = st.file_uploader(
        "Загрузите baseline CSV",
        type=["csv"],
        key="baseline"
    )

with col2:
    st.subheader("Новая выборка")
    new_file = st.file_uploader(
        "Загрузите new CSV",
        type=["csv"],
        key="new"
    )


if baseline_file is not None and new_file is not None:

    try:
        baseline_df = load_csv(baseline_file)
        new_df = load_csv(new_file)

    except Exception as error:
        st.error(f"Ошибка чтения CSV: {error}")
        st.stop()

    st.header("1. Данные")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Baseline")
        st.write(f"Строк: **{len(baseline_df)}**")
        st.dataframe(baseline_df.head())

    with col2:
        st.write("New")
        st.write(f"Строк: **{len(new_df)}**")
        st.dataframe(new_df.head())

    baseline_numeric = set(get_numeric_columns(baseline_df))
    new_numeric = set(get_numeric_columns(new_df))

    common_columns = sorted(baseline_numeric & new_numeric)

    if not common_columns:
        st.error(
            "В CSV нет общих числовых колонок. "
            "Для сравнения нужна числовая колонка с предсказаниями."
        )
        st.stop()

    preferred_columns = [
        "prediction",
        "predicted_price",
        "price",
        "predicted",
        "y_pred"
    ]

    default_column = next(
        (name for name in preferred_columns if name in common_columns),
        common_columns[0]
    )

    prediction_column = st.selectbox(
        "Выберите колонку с предсказаниями",
        options=common_columns,
        index=common_columns.index(default_column)
    )

    baseline_values = get_prediction_values(
        baseline_df, prediction_column
    )

    new_values = get_prediction_values(
        new_df, prediction_column
    )

    if baseline_values.empty or new_values.empty:
        st.error("В выбранной колонке нет корректных числовых значений.")
        st.stop()

    st.header("2. Основные показатели")

    baseline_mean = baseline_values.mean()
    new_mean = new_values.mean()

    baseline_median = baseline_values.median()
    new_median = new_values.median()

    baseline_count = len(baseline_values)
    new_count = len(new_values)

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Baseline: объектов",
        f"{baseline_count:,}"
    )

    metric2.metric(
        "New: объектов",
        f"{new_count:,}",
        delta=f"{new_count - baseline_count:+,}"
    )

    metric3.metric(
        "Разница средних",
        f"{new_mean - baseline_mean:,.2f}"
    )

    stats = pd.DataFrame({
        "Baseline": baseline_values.describe(),
        "New": new_values.describe()
    })

    st.subheader("Описательная статистика")
    st.dataframe(stats.style.format("{:,.2f}"), width="stretch")

    st.header("3. Распределение предсказаний")

    combined_values = np.concatenate([
        baseline_values.to_numpy(),
        new_values.to_numpy()
    ])

    bins = np.histogram_bin_edges(combined_values, bins="auto")

    if len(bins) < 2:
        center = combined_values[0]
        bins = np.array([center - 0.5, center + 0.5])

    baseline_hist, _ = np.histogram(
        baseline_values,
        bins=bins
    )

    new_hist, _ = np.histogram(
        new_values,
        bins=bins
    )

    bin_labels = [
        f"{bins[i]:.2f} – {bins[i + 1]:.2f}"
        for i in range(len(bins) - 1)
    ]

    histogram_df = pd.DataFrame(
        {
            "Baseline": baseline_hist,
            "New": new_hist
        },
        index=bin_labels
    )

    st.subheader("Гистограмма предсказаний")
    st.bar_chart(histogram_df)

    st.subheader("Эмпирическая функция распределения")

    x_min = combined_values.min()
    x_max = combined_values.max()

    if x_min == x_max:
        x_grid = np.array([x_min - 0.5, x_max + 0.5])
    else:
        x_grid = np.linspace(x_min, x_max, 200)

    baseline_sorted = np.sort(baseline_values.to_numpy())
    new_sorted = np.sort(new_values.to_numpy())

    baseline_cdf = (
        np.searchsorted(baseline_sorted, x_grid, side="right")
        / len(baseline_sorted)
    )

    new_cdf = (
        np.searchsorted(new_sorted, x_grid, side="right")
        / len(new_sorted)
    )

    cdf_df = pd.DataFrame(
        {
            "Baseline": baseline_cdf,
            "New": new_cdf
        },
        index=x_grid
    )

    cdf_df.index.name = prediction_column

    st.line_chart(cdf_df)

    st.header("4. Сравнение выборок")

    mean_change = (
        (new_mean - baseline_mean) / abs(baseline_mean) * 100
        if baseline_mean != 0
        else np.nan
    )

    median_change = (
        (new_median - baseline_median) / abs(baseline_median) * 100
        if baseline_median != 0
        else np.nan
    )

    st.write(f"**Изменение среднего:** {mean_change:.2f}%")
    st.write(f"**Изменение медианы:** {median_change:.2f}%")

    st.info(
        "Изменение распределения предсказаний само по себе "
        "не означает ухудшение или улучшение качества модели. "
        "Для оценки качества нужны истинные значения."
    )

else:
    st.info(
        "Загрузите два CSV-файла, чтобы начать сравнение."
    )