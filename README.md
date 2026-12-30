# Prodigy InfoTech — Data Science Internship
## Task 02: Data Cleaning and Exploratory Data Analysis (EDA)

### Project overview
This project performs data cleaning and exploratory data analysis on the Titanic passenger dataset using Python. It explores passenger characteristics and their relationship with recorded survival outcomes through summary statistics and visualizations.

### Objectives
- Load and inspect a real-world dataset.
- Identify and handle missing values and duplicate records.
- Prepare useful features for analysis.
- Explore patterns in passenger survival.
- Create clear visualizations and save the cleaned data.

### Dataset
**Dataset:** Titanic passenger training dataset  
**Source:** [Titanic CSV — DataScienceDojo GitHub repository](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)

The Python script downloads the CSV from the source URL when it runs. An internet connection is required.

### Tools and libraries
- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Requests
- Visual Studio Code

### Project structure
```text
Prodigy_Task_02_Titanic_EDA/
│
├── data/
│   ├── titanic_raw.csv
│   ├── titanic_cleaned.csv
│   └── titanic_encoded.csv
│
├── outputs/
│   ├── 01_survival_count.png
│   ├── 02_age_distribution.png
│   ├── 03_survival_by_sex.png
│   ├── 04_survival_by_class.png
│   ├── 05_age_by_survival.png
│   ├── 06_fare_by_class.png
│   ├── 07_survival_by_family_size.png
│   ├── 08_correlation_heatmap.png
│   └── 09_survival_by_sex_and_class.png
│
├── task02_titanic_eda.py
├── requirements.txt
└── README.md
```

The `data/` and `outputs/` files are generated when the script runs. They may not exist in a fresh clone until execution.

### Data cleaning and preparation
The script:
1. Loads the Titanic CSV and inspects its shape, data types, missing values, and duplicate rows.
2. Removes exact duplicate records.
3. Converts selected columns to numeric data types.
4. Fills missing `Age` values using the median within passenger class and sex groups, with an overall median fallback.
5. Fills missing `Embarked` values using the mode and missing `Fare` values using the median.
6. Creates `has_cabin` and `deck` features before removing the original `Cabin` column, which has many missing values.
7. Extracts passenger title from the `Name` column.
8. Creates `family_size`, `is_alone`, and `age_group` features.
9. Checks possible `Fare` outliers using the IQR rule. These records are retained because unusually high fares may be valid observations.
10. Exports cleaned and encoded datasets.

### Exploratory data analysis
The project calculates descriptive statistics and examines survival rates by sex, passenger class, and age group.

### Visualizations
The script generates the following charts:
1. Passenger survival count.
2. Passenger age distribution.
3. Survival rate by sex.
4. Survival rate by passenger class.
5. Age distribution by survival status.
6. Fare distribution by passenger class.
7. Survival rate by family size.
8. Correlation heatmap of numeric features.
9. Survival rate by sex and passenger class.

### How to run in Visual Studio Code (Windows)

**1. Open the project**
- Open Visual Studio Code.
- Select **File → Open Folder**.
- Choose the `Prodigy_Task_02_Titanic_EDA` project folder.

**2. Open the terminal**
- Select **Terminal → New Terminal**, or press **Ctrl + Shift + `**.

**3. (Recommended) Create a virtual environment**
```powershell
py -m venv .venv
```

Activate it in PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt in the VS Code terminal and run:
```cmd
.venv\Scripts\activate.bat
```

**4. Install dependencies**
```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**5. Run the analysis**
```powershell
python task02_titanic_eda.py
```

The script downloads the dataset, performs the analysis, and creates the `data/` and `outputs/` folders and their files.

### Expected output files
**Data files**
- `data/titanic_raw.csv` — downloaded source dataset.
- `data/titanic_cleaned.csv` — cleaned dataset with engineered features.
- `data/titanic_encoded.csv` — dataset with categorical variables converted into indicator columns.

**Chart files**
- Nine PNG visualizations saved in `outputs/`.

### Key observations
Use the actual numerical results printed by the script and the generated charts to write your final observations. Common comparisons include survival by sex, passenger class, age group, and family size. Do not treat descriptive associations as proof of causation.

### Conclusion
This project demonstrates a basic data science workflow: data loading, inspection, cleaning, feature engineering, exploratory analysis, visualization, and exporting processed data. It provides practice in using Python libraries to identify and communicate patterns in a dataset.

### Author
**Name:** [ Sarthak Thool ]  
**Internship:** Data Science Intern — Prodigy InfoTech  
**Task:** Task 02 — Data Cleaning and Exploratory Data Analysis
