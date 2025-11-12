
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

#......ML Models
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor
)
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    r2_score, mean_absolute_error, mean_squared_error
)
from sklearn.metrics import classification_report

#......STREAMLIT CONFIGURATION

st.set_page_config(page_title="COVID-19 Data Analysis", layout="wide")
st.title("COVID-19 Data Analysis Dashboard")
st.markdown("Interactive Data Visualization and Machine Learning Insights")


#>>>>>>>>>>>>>>>>>>>>1.LOAD FIXED DATA

data = pd.read_csv("./data.csv")
#replace data source file location
data.fillna(0, inplace=True)
st.success("Dataset Loaded Successfully!")
st.write("**Data Shape:**", data.shape)


#.....SIDEBAR CONTROLS
#bootstrap, emojipedia

st.sidebar.header("Controls")

regions = ["All"] + sorted(data["WHO Region"].dropna().unique().tolist())
selected_region = st.sidebar.selectbox("Select WHO Region", regions)

if selected_region != "All":
    filtered_data = data[data["WHO Region"] == selected_region]
else:
    filtered_data = data.copy()

countries = ["All"] + sorted(filtered_data["Country/Region"].dropna().unique().tolist())
selected_country = st.sidebar.selectbox("Select Country", countries)

if selected_country != "All":
    filtered_data = filtered_data[filtered_data["Country/Region"] == selected_country]

#......Model Type
st.sidebar.markdown("---")
model_type = st.sidebar.radio("Select Task", ["Classification", "Regression", "Clustering"])

#.......Model Selection
st.sidebar.markdown("### Model Selection")
class_model_name = st.sidebar.selectbox(
    "Classification Model", ["Logistic Regression", "Random Forest", "Gradient Boosting"]
)
reg_model_name = st.sidebar.selectbox(
    "Regression Model", ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]
)

#......Clustering Parameters
st.sidebar.markdown("---")
st.sidebar.markdown("### Clustering Options")
n_clusters = st.sidebar.slider("Number of Clusters (KMeans & Hierarchical)", 2, 10, 5)
eps = st.sidebar.slider("DBSCAN eps", 0.2, 2.0, 0.8, 0.1)
min_samples = st.sidebar.slider("DBSCAN min_samples", 2, 10, 4)
pca_dim = st.sidebar.radio("PCA Visualization, K-Means Clustering", ["2D", "3D"])

st.sidebar.markdown("---")
st.sidebar.info("Tip: Adjust clustering parameters or model type for different insights!")


#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>2.FEATURE ENGINEERING

data['DeathRate'] = (data['Deaths'] / (data['Confirmed'] + 1)) * 100
data['RecoveryRate'] = (data['Recovered'] / (data['Confirmed'] + 1)) * 100
data['ActiveRatio'] = (data['Active'] / (data['Confirmed'] + 1)) * 100
threshold = data['DeathRate'].mean()
data['HighDeathRate'] = (data['DeathRate'] > threshold).astype(int)


#>>>>>>>>>>>>>>>>>>>>>>>>>>>>3.EDA VISUALIZATIONS


#....ALL countries based on Confirmed cases (Streamlit table replacement)
st.subheader("Interactive Table")
topALL_confirmed = data.sort_values('Confirmed', ascending=False)
topALL_confirmed_table = topALL_confirmed[['Country/Region', 'Confirmed', 'Deaths', 'Recovered', 'Active',
                                         'New cases', 'New deaths', 'New recovered', 'Deaths / 100 Cases',
                                         'Recovered / 100 Cases', 'Deaths / 100 Recovered',
                                         'Confirmed last week', '1 week change', '1 week % increase', 'WHO Region']]
st.dataframe(topALL_confirmed_table, width='stretch')

#st.subheader("Summary Statistics")
#st.write(data.describe())
st.subheader("Summary Statistics")
data.replace([np.inf, -np.inf], np.nan, inplace=True)
data.fillna(0, inplace=True)
st.write(data.describe())


#......Distribution
fig, ax = plt.subplots(figsize=(12, 6))
sns.histplot(data['Confirmed'], bins=30, kde=True, ax=ax)
ax.set_title("Distribution of Confirmed Cases")
st.pyplot(fig)

#.....Pairplot (sampled for speed)
st.subheader("Pairwise Relationships of Key COVID-19 Variables (sampled)")
pairplot_fig = sns.pairplot(
    data.sample(min(200, len(data)))[['Confirmed', 'Deaths', 'Recovered', 'Active']]
)
st.pyplot(pairplot_fig.fig)

#.....Correlation Heatmap
st.subheader("Correlation Heatmap")
fig, ax = plt.subplots(figsize=(12, 8))
sns.heatmap(filtered_data.select_dtypes(include=np.number).corr(), annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)


#......Sunburst
st.subheader("Confirmed Cases by WHO Region and Country")
fig = px.sunburst(
    filtered_data,
    path=['WHO Region', 'Country/Region'],
    values='Confirmed',
    color='WHO Region',
    color_discrete_sequence=px.colors.qualitative.Set3,
    width=500,     # =figsize width, height
    height=500     
)
st.plotly_chart(fig, width='stretch')

#......Global Pie Chart
st.subheader("Global COVID-19 Case Outcome Distribution")
total_active = data['Active'].sum()
total_recovered = data['Recovered'].sum()
total_deaths = data['Deaths'].sum()
labels = ['Active', 'Recovered', 'Deaths']
values = [total_active, total_recovered, total_deaths]
colors = ['#66b3ff', '#99ff99', '#ff6666']

fig = px.pie(
    names=labels,
    values=values,
    color=labels,
    color_discrete_sequence=colors,
    title="Global COVID-19 Case Outcome Distribution",
    hole=0 #for a normal pie chart; set >0 for donut chart
)

#hover info
fig.update_traces(
    hoverinfo='label+percent+value',
    textinfo='percent+label',
    textfont_size=14,
    pull=[0.05, 0.05, 0.05]  #explode effect
)
st.plotly_chart(fig, width='stretch')


#.......Recovered cases by Country
st.subheader("Recovered COVID-19 Cases by Country")
data_sorted = data.sort_values('Recovered', ascending=True)
fig = px.bar(
    data_sorted,
    x='Recovered',
    y='Country/Region',
    orientation='h',
    color='Recovered',
    color_continuous_scale='rainbow'
    #title='Number of Recovered COVID-19 Cases by Country'
)
fig.update_layout(height=1200)
st.plotly_chart(fig, width='stretch')

#......New cases by Region
st.subheader("New COVID-19 Cases, Deaths, and Recoveries by WHO Region")
region_summary = data.groupby('WHO Region')[['New cases', 'New deaths', 'New recovered']].sum().reset_index()
region_long = region_summary.melt(id_vars='WHO Region',
                                  value_vars=['New cases', 'New deaths', 'New recovered'],
                                  var_name='Case Type',
                                  value_name='Count')
fig = px.bar(
    region_long,
    x='WHO Region',
    y='Count',
    color='Case Type',
    barmode='group',
    text='Count'
    #title='New COVID-19 Cases, Deaths, and Recoveries by WHO Region'
)
fig.update_layout(xaxis_tickangle=-45, height=700)
st.plotly_chart(fig, width='stretch')

#.....Top 10 countries
st.subheader("Top 10 Countries by Confirmed Cases")
top10_confirmed = data.sort_values('Confirmed', ascending=False).head(10)
st.dataframe(
    top10_confirmed[['Country/Region', 'Confirmed', 'Deaths', 'Recovered', 'Active',
                     'New cases', 'New deaths', 'New recovered', 'Deaths / 100 Cases',
                     'Recovered / 100 Cases', 'Deaths / 100 Recovered',
                     'Confirmed last week', '1 week change', '1 week % increase',
                     'WHO Region']].style.background_gradient(cmap='Reds')
)


#>>>>>>>>>>>>>>>>>>>>>>>>>4.MODELING (CLASSIFICATION / REGRESSION)

features = ['Confirmed', 'Deaths', 'Recovered', 'Active', 'RecoveryRate', 'ActiveRatio']
target_class = 'HighDeathRate'
target_reg = 'Deaths'

X = data[features]
y_class = data[target_class]
y_reg = data[target_reg]
scaler = StandardScaler()

#....CLASSIFICATION
if model_type == "Classification":
    st.header("Classification Model")
    X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2, random_state=42)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if class_model_name == "Logistic Regression":
        model = LogisticRegression()
    elif class_model_name == "Random Forest":
        model = RandomForestClassifier(random_state=42)
    else:
        model = GradientBoostingClassifier(random_state=42)

    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    st.write(f"### {class_model_name} Results")
    #st.text(classification_report(y_test, preds))
    #from sklearn.metrics import classification_report
    report = classification_report(y_test, preds)
    st.markdown(f"""
    ```
    {report}
    
    """)
    st.write("Accuracy:", f"{accuracy_score(y_test, preds):.4f}")

    fig, ax = plt.subplots()
    sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt='d', cmap='Blues', ax=ax)
    st.pyplot(fig)

#.....REGRESSION
elif model_type == "Regression":
    st.header("Regression Model")
    X_train, X_test, y_train, y_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    if reg_model_name == "Linear Regression":
        model = LinearRegression()
    elif reg_model_name == "Decision Tree":
        model = DecisionTreeRegressor(random_state=42)
    elif reg_model_name == "Random Forest":
        model = RandomForestRegressor(random_state=42)
    else:
        model = GradientBoostingRegressor(random_state=42)

    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)

    #st.write(f"### {reg_model_name} Results")
    #st.write("R²:", f"{r2_score(y_test, preds):.4f}")
    #st.write("MAE:", f"{mean_absolute_error(y_test, preds):.2f}")
    #st.write("RMSE:", f"{np.sqrt(mean_squared_error(y_test, preds)):.2f}")

    #Compute metrics
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))

    #Display results in a cleaner format
    st.write(f"### {reg_model_name} Results")
    st.markdown(f"""
    ```
    R² Score : {r2:.4f}
    MAE      : {mae:.2f}
    RMSE     : {rmse:.2f}
    ```
    """)

    fig, ax = plt.subplots()
    ax.scatter(y_test, preds, alpha=0.6)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    ax.set_xlabel("Actual Deaths")
    ax.set_ylabel("Predicted Deaths")
    st.pyplot(fig)


#>>>>>>>>>>>>>>>>>>>>>>5.INTERACTIVE CLUSTERING

else:
    st.header("Interactive Clustering Analysis")

    X_cluster = data[['Confirmed', 'Deaths', 'Recovered', 'Active', 'DeathRate', 'RecoveryRate']]
    X_scaled = scaler.fit_transform(X_cluster)

    #....K-MEANS
    st.subheader(f"K-Means Clustering (k={n_clusters})")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    data['KMeans_Cluster'] = kmeans.fit_predict(X_scaled)
    st.dataframe(data['KMeans_Cluster'].value_counts().rename_axis('Cluster').reset_index(name='Count'))

    #.....Visualization
    if pca_dim == "2D":
        pca = PCA(n_components=2)
        pca_data = pca.fit_transform(X_scaled)
        fig = px.scatter(
            x=pca_data[:, 0], y=pca_data[:, 1],
            color=data['KMeans_Cluster'].astype(str),
            title="K-Means Clusters (2D PCA Projection)"
        )
        st.plotly_chart(fig, width='stretch')
    else:
        pca = PCA(n_components=3)
        pca_data = pca.fit_transform(X_scaled)
        fig = px.scatter_3d(
            x=pca_data[:, 0], y=pca_data[:, 1], z=pca_data[:, 2],
            color=data['KMeans_Cluster'].astype(str),
            title="K-Means Clusters (3D PCA Projection)"
        )
        st.plotly_chart(fig, width='stretch')

    #.....HIERARCHICAL 
    st.subheader(f"Hierarchical Clustering (n={n_clusters})")
    h_clus = AgglomerativeClustering(n_clusters=n_clusters)
    data['HCluster'] = h_clus.fit_predict(X_scaled)
    fig = px.scatter(
        x=data['Confirmed'], y=data['Deaths'],
        color=data['HCluster'].astype(str),
        title="Hierarchical Clustering (Confirmed vs Deaths)"
    )
    st.plotly_chart(fig, width='stretch')

    #....DBSCAN
    st.subheader(f"DBSCAN (eps={eps}, min_samples={min_samples})")
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    data['DBSCAN_Cluster'] = dbscan.fit_predict(X_scaled)
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(X_scaled)
    fig = px.scatter(
        x=pca_data[:, 0], y=pca_data[:, 1],
        color=data['DBSCAN_Cluster'].astype(str),
        title="DBSCAN Clusters (2D PCA Projection)"
    )
    st.plotly_chart(fig, width='stretch')


#>>>>>>>>>>>>>>>>>>>>>>>6.SUMMARY

st.header("Summary of Models and Insights")
st.markdown("""
**Classification Models:** Logistic Regression, Random Forest, Gradient Boosting  
**Regression Models:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting  
**Clustering:** K-Means, Hierarchical, DBSCAN 
""")
#**Clustering:** K-Means (adjustable k), Hierarchical (adjustable k), DBSCAN (adjustable eps/min_samples)  
st.success("Interactive Analysis Complete! Adjust sidebar options to explore further.")
