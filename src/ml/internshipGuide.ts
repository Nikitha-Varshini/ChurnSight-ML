export interface GuideSection {
  stepNumber: string;
  title: string;
  summary: string;
  blocks: Array<{
    heading: string;
    body?: string;
    code?: string;
    bullets?: string[];
  }>;
}

export const INTERNSHIP_GUIDE_SECTIONS: GuideSection[] = [
  {
    stepNumber: 'Step 1',
    title: 'Project Architecture',
    summary: 'How raw customer records flow cleanly from CSV storage to real-time Streamlit predictions without data leakage.',
    blocks: [
      {
        heading: 'End-to-End Pipeline Flow',
        code: `IBM Telco CSV (7,043 rows)
      │
      ▼
src/preprocessing.py  ──► Remove customerID, coerce TotalCharges to numeric
      │
      ▼
80/20 Stratified Split (random_state=42)
      ├── 80% Train (5,634 rows) ──► Fit SimpleImputer + StandardScaler + OneHotEncoder
      │                                     │
      │                                     ▼
      │                              Train 3 Models: Logistic Reg. / Decision Tree / Random Forest
      │
      └── 20% Test (1,409 rows)  ──► Evaluate Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
                                            │
                                            ▼
                                     Save best Pipeline -> models/best_churn_model.joblib
                                            │
                                            ▼
                              app.py (Streamlit Web Dashboard) -> Single-Customer Prediction & Tips`,
      },
      {
        heading: 'Why This Design Prevents Data Leakage',
        body: 'Many beginner ML tutorials calculate the median or scale features on the entire dataset before splitting. That leaks test-set statistics into training. Here, SimpleImputer, StandardScaler, and OneHotEncoder sit inside a single scikit-learn Pipeline fitted only on the 80% training split and reused verbatim in Streamlit.',
      },
    ],
  },
  {
    stepNumber: 'Step 2',
    title: 'Project Folder Structure',
    summary: 'Clean, modular structure separating data, notebooks, saved models, reusable Python source files, and the Streamlit UI.',
    blocks: [
      {
        heading: 'Folder Tree',
        code: `Customer_Churn_Prediction/
├── dataset/
│   └── Telco-Customer-Churn.csv      # IBM Telco dataset (included in zip download)
├── notebooks/
│   └── churn_analysis.ipynb          # Exploratory analysis & modeling walkthrough
├── models/
│   ├── best_churn_model.joblib       # Best Pipeline (created after training)
│   ├── all_models.joblib             # All 3 trained Pipelines
│   └── metrics.json                  # Exact computed test metrics
├── src/
│   ├── __init__.py                   # Makes src a Python package
│   ├── config.py                     # Paths, feature lists, constants
│   ├── preprocessing.py              # Cleaning + ColumnTransformer pipeline
│   ├── train.py                      # Trains & compares all 3 algorithms
│   ├── predict.py                    # Loads Joblib model & recommends actions
│   └── eda.py                        # Exports Matplotlib/Seaborn charts
├── screenshots/                      # Generated EDA & dashboard images
├── app.py                            # Interactive Streamlit web dashboard
├── requirements.txt                  # Python library list
├── README.md                         # Project documentation
└── .gitignore                        # Keeps repo clean on GitHub`,
      },
    ],
  },
  {
    stepNumber: 'Step 3',
    title: 'Install Python & Configure VS Code (Windows 10/11)',
    summary: 'Exact beginner setup instructions for a fresh Windows computer.',
    blocks: [
      {
        heading: 'Install Python 3.11 or 3.12',
        bullets: [
          'Go to https://www.python.org/downloads/ and click Download Python.',
          'Run the installer and check the box "Add python.exe to PATH" at the bottom before clicking Install Now.',
          'Verify installation by opening PowerShell or Command Prompt and running python --version.',
        ],
      },
      {
        heading: 'Configure VS Code',
        bullets: [
          'Download Visual Studio Code from https://code.visualstudio.com/ and install it.',
          'Open VS Code Extensions (Ctrl + Shift + X) and install "Python" (by Microsoft) and "Jupyter" (by Microsoft).',
          'Extract Customer_Churn_Prediction.zip and open that folder via File → Open Folder.',
          'Open the integrated terminal in VS Code using Ctrl + ` (backtick).',
        ],
      },
    ],
  },
  {
    stepNumber: 'Step 4–9',
    title: 'Dataset, Commands, Training & Launching Streamlit',
    summary: 'Run these exact terminal commands inside the Customer_Churn_Prediction/ folder in VS Code.',
    blocks: [
      {
        heading: 'Create Virtual Environment & Install Packages',
        code: `python -m venv venv
venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt`,
      },
      {
        heading: 'Dataset Placement',
        body: 'When you click "Download Project Zip" at the top of this app, Telco-Customer-Churn.csv is already placed inside dataset/. If downloading manually from IBM GitHub, save it as dataset/Telco-Customer-Churn.csv.',
        code: `curl -L https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv -o dataset\\Telco-Customer-Churn.csv`,
      },
      {
        heading: 'Train Models & Save Joblib Artifacts',
        code: `python -m src.train`,
        body: 'This trains Logistic Regression, Decision Tree, and Random Forest on an 80/20 stratified split, prints real Accuracy/Precision/Recall/F1/ROC-AUC scores, saves models/best_churn_model.joblib, and exports models/metrics.json.',
      },
      {
        heading: 'Generate EDA Charts (Optional for Report)',
        code: `python -m src.eda`,
        body: 'Saves 6 high-resolution PNG charts (churn distribution, contracts, monthly charges, tenure, correlation heatmap, model comparison) into screenshots/.',
      },
      {
        heading: 'Launch the Streamlit Web Application',
        code: `streamlit run app.py`,
        body: 'Your browser automatically opens http://localhost:8501 with the interactive dashboard. Press Ctrl + C in the terminal to stop the server.',
      },
    ],
  },
  {
    stepNumber: 'Step 10–11',
    title: 'Sample Test Inputs, Feature Checklist & Troubleshooting',
    summary: 'Verify every module before demonstrating the project to your internship team lead.',
    blocks: [
      {
        heading: 'Test Profiles to Enter in the Prediction Form',
        bullets: [
          'High-Risk Test: Female, Non-Senior, No Partner, No Dependents, Tenure = 2 mo, Fiber optic, No Online Security, No Tech Support, Month-to-month, Electronic check, Monthly = $95.60, Total = $191.20 → Expected: Likely to Churn (high risk).',
          'Low-Risk Test: Male, Non-Senior, Partner = Yes, Dependents = Yes, Tenure = 64 mo, DSL, Online Security = Yes, Tech Support = Yes, Two year, Bank transfer (automatic), Monthly = $82.50, Total = $5,280.00 → Expected: Likely to Stay (low risk).',
        ],
      },
      {
        heading: 'Common Errors & Quick Fixes',
        bullets: [
          'ModuleNotFoundError: No module named "src" → Run python -m src.train (with -m) from the root Customer_Churn_Prediction folder, not inside src/.',
          'PowerShell Execution Policy blocked venv\\Scripts\\activate → Run Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser once, then re-activate.',
          'streamlit: term not recognized → Ensure your (venv) environment is activated and re-run pip install -r requirements.txt.',
          'TotalCharges error when loading CSV → Handled automatically by pd.to_numeric(..., errors="coerce") and SimpleImputer inside the Pipeline.',
        ],
      },
    ],
  },
  {
    stepNumber: 'Step 13–15',
    title: 'Report Structure, Presentation Outline & GitHub Deployment',
    summary: 'Ready-to-use outlines for your final internship report, viva presentation, and live deployment.',
    blocks: [
      {
        heading: 'Internship Project Report Chapters',
        bullets: [
          '1. Abstract & Executive Summary (problem statement, dataset, best model metrics, business value)',
          '2. Introduction & Objectives (why telecom churn costs 5–7× more than retention)',
          '3. Literature Review & Technology Stack (Pandas, Scikit-learn, Joblib, Streamlit)',
          '4. System Architecture & Methodology (6 development phases, zero-leakage Pipeline diagram)',
          '5. Exploratory Data Analysis (insert screenshots/01–05 PNG charts with plain-English takeaways)',
          '6. Model Development & Experimental Results (comparison table, confusion matrix, ROC-AUC discussion)',
          '7. Web Application Screenshots & Testing (Dashboard, Prediction results, Analytics filters)',
          '8. Conclusion, Limitations & Future Enhancements (SHAP explainability, XGBoost, CRM webhook integration)',
        ],
      },
      {
        heading: '10-Slide Final Presentation Outline',
        bullets: [
          'Slide 1: Title, Student Name, Internship Domain & Date',
          'Slide 2: Business Problem — Cost of Customer Churn',
          'Slide 3: Project Objectives & 15-Day Execution Timeline',
          'Slide 4: IBM Telco Dataset Overview (7,043 rows, 21 columns)',
          'Slide 5: Data Cleaning & Zero-Leakage Preprocessing Pipeline',
          'Slide 6: Key EDA Findings (Contract, Tenure, Monthly Charges)',
          'Slide 7: ML Algorithms Compared (Logistic Reg., Decision Tree, Random Forest)',
          'Slide 8: Model Evaluation Metrics & Confusion Matrix',
          'Slide 9: Live Streamlit Dashboard Demo (Predict + Retention Plan)',
          'Slide 10: Conclusion, Key Takeaways & Future Scope',
        ],
      },
      {
        heading: 'GitHub Upload & Streamlit Cloud Deployment',
        code: `git init
git add .
git commit -m "Initial commit: Customer Churn Prediction ML System"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/customer-churn-prediction.git
git push -u origin main`,
        body: 'Then visit https://share.streamlit.io, sign in with GitHub, click "New app", select your repository, set Main file path to app.py, and click Deploy. Be sure models/best_churn_model.joblib and models/metrics.json are committed so the live app loads instantaneously.',
      },
    ],
  },
];
