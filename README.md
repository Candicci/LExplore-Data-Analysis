# Bachelor’s Project @Léxplore : Analyzing Cyanobacteria Evolution in the lake Léman 

## Overview

This Bachelor's project aims to investigate the **ecological evolution of cyanobacteria in the lake Léman** using environmental metadata collected at the **Léxplore floating platform** (Pully, Switzerland) and under the supervision of Dr A. Carratala. This will cover a three-month period (September–December 2025) with a focus on identifying patterns, correlations and predictive models for cyanobacterial growth in relation to external, environmental variables such as **water temperature, pH, and depth**. I will do my best within that timeframe to meet the objectives I would have set.

The project combines **algorithms** and **machine learning** techniques to analyze time-series and tabular data provided in Excel or CSV format.

🔗 [More about the Léxplore platform] Link for reference : https://www.epfl.ch/research/domains/limnc/projects/lexplore/


---

## 🎯 Objectives

- Analyze and preprocess environmental and genomic datasets related to cyanobacteria.
- Identify **key environmental drivers** of cyanobacterial growth and bloom formation.
- Develop **predictive models** to anticipate bloom events and understand their seasonal evolution in the lake Léman.
- Provide **interpretable insights** for lake monitoring and ecological / water management.

---

## 🧪 Methodology

1. **Data Preprocessing**
   - Cleaning and normalizing datasets
   - Remove noise, interpolate missing values

2. **Graph Construction**
   - Build similarity graphs (between time points or between genetic profiles)
   - Nodes represent individuals (bacteria)
   - Edges might represent genomic similarity
   - Edge weights = degree of similarity or co-occurrence (if graph is undirected, else make graph dynamic to track blooms over time)
   - Use BFS/DFS to find clusters
   - Apply MST to simplify data
   - Visualize evolving networks (temporal graphs)

3. **Clustering / Data Analysis**
   - **Regression**: Linear Regression, Decision Trees, Random Forests
   - **Classification**: SVM, k-NN, basic Neural Networks
   - Clustering (Louvain method) to detect patterns and communities (genetic relationships, bacterial exchanges...) 
  

4. **Model Interpretability**
   - Identify environmental drivers and analyze feature importance and influence
   - SHAP, decision trees, visual graphs
   - Build dashboard for lake managers
   - [if remaining time : build a predictive modeling using ML tools
         - Train supervised model
         - Evaluate with cross-validation]


5. **Reporting and Data Visualization**
   - Generation of reports and dashboards (Plotly Dash or Tableau)
   - Final written report in LaTeX + oral defense in front of jury at the end of the semester.
 

---

## 🗂️ Repository Structure
Bachelors-Project
│
├── data/
│ ├── raw/
│ └── processed/
│
├── notebooks/
│ └── 00_data_setup.ipynb     # data loading, cleaning, handling outliers
│ └── 01_graph_clustering.ipynb
│ └── 02_blooms_prediction.ipynb    # model training, SHAP analysis
│
├── src/
│ ├── preprocessing.py  # functions for data cleaning and merging
│ ├── build_graph.py    # Louvain method for building clusters, graph analysis
│ ├── train_model.py    # model training, evaluation
│ └── utils.py          # common helper functions
│
├── models/
├── visuals/            # plots, graphs, SHAP images, cluster maps
├── requirements.txt    # all dependencies
├── .gitignore          # ignore models/, __pycache__, .DS_Store, etc.
├── README.md           # project overview, goals & results



## 📦 Dependencies 

This project is developed in Python. The main libraries that have been used are the following :

- `pandas`, `numpy`
- `matplotlib`, `seaborn`, `plotly`
- `scikit-learn`
- `shap`, `lime`
- `jupyter`, `notebook`
