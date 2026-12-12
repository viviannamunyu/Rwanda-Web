# The Rwandan Web: A Big Data Analytics Project

## Project Overview

The Rwanda Web project investigates the size, language distribution, structure, and connectivity of the Rwandan web using large-scale web data collected from Common Crawl.

The project applies Big Data technologies and analytical techniques to answer three main questions:

1. How large is the Rwandan web, and how is it distributed across `.gov.rw`, `.ac.rw`, `.co.rw`, and other domains?
2. How much of the Rwandan web is in Kinyarwanda, and how does its language distribution vary?
3. How is the Rwandan web connected through hyperlinks, and which websites play important roles in the network?

## Project Objectives

- Collect and process web pages relevant to Rwanda.
- Extract useful information from large-scale web crawl datasets.
- Analyse the distribution of Rwandan web domains.
- Identify the languages used across the collected pages.
- Detect near-duplicate web pages.
- Analyse hyperlinks and the structure of the Rwandan web.
- Build a search engine for the collected web pages.
- Present findings through visualisations and analytical outputs.

## Project Stages

### Stage 1: Data Collection

Collect web data from Common Crawl and identify pages associated with Rwanda.

Activities include:
- Accessing Common Crawl WARC records.
- Extracting relevant web pages.
- Identifying Rwandan domains.
- Saving collected data in the bronze data layer.

### Stage 2: Data Processing

Clean, transform, and prepare the collected web data for analysis.

Activities include:
- Extracting and cleaning web page content.
- Processing URLs and domain information.
- Preparing structured datasets.
- Performing exploratory analysis.

### Stage 3: Advanced Web Analysis

Apply analytical techniques to understand the characteristics and connectivity of the Rwandan web.

Activities include:
- Language identification and analysis.
- Near-duplicate detection using MinHash and Locality-Sensitive Hashing (LSH).
- Link analysis using PageRank.
- Building a TF-IDF-based search engine.

### Stage 4: Answering the Research Questions

Use the processed datasets and analytical results to investigate:

1. The size and domain distribution of the Rwandan web.
2. The prevalence and distribution of Kinyarwanda.
3. The hyperlink structure and connectivity of Rwandan websites.

Results are presented through tables, visualisations, and analytical summaries.

## Technologies Used

- **Python** – Main programming language.
- **Apache Spark (PySpark)** – Distributed data processing.
- **Pandas** – Data manipulation and analysis.
- **Scikit-learn** – Text processing and TF-IDF.
- **MinHash and LSH** – Near-duplicate detection.
- **Network Analysis / PageRank** – Web connectivity analysis.
- **Streamlit** – Interactive data dashboard.
- **Git and GitHub** – Version control and collaboration.
- **Common Crawl** – Source of web crawl data.

## Project Structure

```text
Rwanda-Web/
│
├── data/
│   ├── bronze/          # Raw collected data
│   ├── silver/          # Cleaned and extracted data
│   └── processed/       # Processed analytical datasets
│
├── src/
│   ├── common_crawl.py
│   ├── scraper.py
│   ├── spark_processing.py
│   ├── language_analysis.py
│   ├── minhash.py
│   ├── pagerank.py
│   ├── search_engine.py
│   ├── search.py
│   └── stage4_answers.py
│
├── outputs/
│   ├── stage4/          # Stage 4 analytical results
│   └── tables/          # Generated tables and reports
│
├── app.py               # Streamlit dashboard
├── README.md
└── .gitignore
```

*Note: The structure above highlights the main project components; additional files may be present.*

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/viviannamunyu/Rwanda-Web.git
cd Rwanda-Web
```

### 2. Create and activate a Python environment

```bash
conda create -n bda python=3.11 -y
conda activate bda
```

### 3. Install dependencies

Install the required project libraries according to the project environment and dependency configuration.

For example:

```bash
pip install pyspark pandas numpy scikit-learn streamlit matplotlib plotly
```

### 4. Run the application

```bash
streamlit run app.py
```

## Data Management

The project follows a layered data organisation approach:

- **Bronze:** Raw data collected from Common Crawl.
- **Silver:** Extracted and cleaned web page data.
- **Processed:** Structured datasets prepared for analysis.

Large datasets and generated intermediate files are excluded from GitHub using `.gitignore`.

## Expected Outcomes

The project aims to provide insights into:

- The estimated size and composition of the Rwandan web.
- The distribution of websites across Rwandan domain categories.
- The representation of Kinyarwanda and other languages.
- The identification of duplicate and near-duplicate web pages.
- The most influential websites based on hyperlink structure.
- Search and discovery of relevant Rwandan web pages.

## Contributors

Group project developed as part of the Big Data Analytics coursework at the African Institute for Mathematical Sciences (AIMS).

## Repository

GitHub: https://github.com/viviannamunyu/Rwanda-Web

---

**Project:** The Rwandan Web  
**Course:** Big Data Analytics  
**Institution:** African Institute for Mathematical Sciences (AIMS)
