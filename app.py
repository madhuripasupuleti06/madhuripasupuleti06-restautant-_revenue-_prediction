import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import io
import os


st.set_page_config(page_title="Restaurant Revenue Predictor", layout="wide")


@st.cache_data
def load_default_data(path):
	return pd.read_csv(path)


def train_model(X, y, model_name, params):
	if model_name == "RandomForest":
		m = RandomForestRegressor(**params, random_state=42)
	else:
		m = LinearRegression()
	m.fit(X, y)
	return m


def main():
	st.title("Restaurant Revenue — Streamlit Demo")

	st.sidebar.header("Data & Model")
	uploaded = st.sidebar.file_uploader("Upload CSV (optional)", type=["csv"]) 

	use_default = False
	default_path = "Restaurant_revenue (1).csv"
	if uploaded is None:
		if os.path.exists(default_path):
			use_default = st.sidebar.checkbox("Use included dataset", value=True)
		else:
			st.sidebar.info("No default dataset found in project root.")

	if uploaded is not None:
		df = pd.read_csv(uploaded)
	elif use_default:
		df = load_default_data(default_path)
	else:
		st.info("Upload a CSV or place the dataset file in project root named: 'Restaurant_revenue (1).csv'")
		st.stop()

	st.subheader("Data preview")
	st.dataframe(df.head())
	st.markdown(f"**Rows:** {df.shape[0]} — **Columns:** {df.shape[1]}")

	with st.expander("Column types & missing values"):
		types = pd.DataFrame({'dtype': df.dtypes, 'missing': df.isna().sum()})
		st.dataframe(types)

	cols = list(df.columns)
	target = st.sidebar.selectbox("Select target column", cols, index=len(cols)-1)
	feature_candidates = [c for c in cols if c != target]
	selected = st.sidebar.multiselect("Select features (leave blank = all numeric)", feature_candidates)

	if not selected:
		X = df.select_dtypes(include=[np.number]).copy()
		if target in X.columns:
			X = X.drop(columns=[target])
	else:
		X = df[selected].copy()

	y = df[target].copy()

	st.sidebar.header("Model settings")
	model_choice = st.sidebar.selectbox("Model", ["RandomForest", "LinearRegression"]) 
	test_size = st.sidebar.slider("Test fraction", 0.05, 0.5, 0.2)

	rf_n_estimators = st.sidebar.number_input("RF: n_estimators", min_value=10, max_value=1000, value=100, step=10)

	if st.sidebar.button("Train model"):
		X_clean = X.copy()
		# simple numeric-only pipeline: drop rows with NA
		df_train = pd.concat([X_clean, y], axis=1).dropna()
		y_train = df_train[target]
		X_train = df_train.drop(columns=[target]) if target in df_train.columns else df_train[X_clean.columns]

		X_tr, X_te, y_tr, y_te = train_test_split(X_train, y_train, test_size=test_size, random_state=42)
		params = {'n_estimators': int(rf_n_estimators)} if model_choice == "RandomForest" else {}
		model = train_model(X_tr, y_tr, model_choice, params)

		preds = model.predict(X_te)
		mse = mean_squared_error(y_te, preds)
		r2 = r2_score(y_te, preds)

		st.success("Model trained")
		st.metric("MSE", f"{mse:.4f}")
		st.metric("R2", f"{r2:.4f}")

		# show feature importances if RF
		if model_choice == "RandomForest":
			try:
				importances = model.feature_importances_
				fi = pd.Series(importances, index=X_tr.columns).sort_values(ascending=False)
				st.subheader("Feature importances")
				st.dataframe(fi.head(30))
			except Exception:
				pass

		buf = io.BytesIO()
		joblib.dump(model, buf)
		buf.seek(0)
		st.download_button("Download model (.pkl)", data=buf, file_name="restaurant_model.pkl")

	st.sidebar.markdown("---")
	st.sidebar.write("Quick actions")
	if st.sidebar.button("Show correlations"):
		corr = df.select_dtypes(include=[np.number]).corr()
		st.subheader("Correlation matrix (numeric columns)")
		st.dataframe(corr)


if __name__ == "__main__":
	main()
