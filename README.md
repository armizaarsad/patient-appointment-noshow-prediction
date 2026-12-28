
# Patient Appointment No-Show Prediction

A Machine Learning-Based Decision Support Application for Outpatient Appointment Management.

## 1. Project Overview

This project develops a machine learning-based application to estimate the likelihood of patients missing scheduled outpatient appointments. The application supports proactive appointment management by identifying appointments that may require additional confirmation or follow-up.

The project extends a previous healthcare analytics assignment through model deployment and interactive technical visualisation.

## 2. Project Objectives

- Identify factors associated with patient appointment no-shows.
- Develop and evaluate a Decision Tree classification model.
- Deploy the trained model through an interactive Streamlit application.
- Support appointment management through risk-based follow-up recommendations.

## 3. Dataset

- Dataset: Medical Appointment No Shows
- Source: Kaggle
- Location: Brazil
- Year: 2016
- Original records: 110,527 appointments
- Cleaned records: 110,521 appointments

Dataset source:
https://www.kaggle.com/datasets/joniarroba/noshowappointments

## 4. Machine Learning Model

| Component | Description |
|---|---|
| Algorithm | Decision Tree Classifier |
| Problem Type | Binary Classification |
| Maximum Depth | 5 |
| Minimum Samples per Leaf | 100 |
| Decision Threshold | 0.25 |
| Training Records | 88,441 |
| Testing Records | 22,080 |
| Validation Approach | Patient-grouped train-test split |

### Input Features

- Patient Age
- Waiting Days
- Appointment Weekday

### Target Variable

- 0 — Attended
- 1 — No-show
  
### Model Training and Evaluation

The complete machine learning workflow is documented in
[Model Training Notebook](MAXD5213_Individual_Project_NoShow_Prediction.ipynb), including:

- Data cleaning and preprocessing
- Feature engineering
- Patient-level train-test splitting
- Decision Tree model training
- Model performance evaluation
- Threshold sensitivity analysis
- Model export for Streamlit deployment

The notebook is provided to support transparency and reproducibility.
## 5. Model Performance

The following results were obtained from the held-out test dataset using a classification threshold of 0.25.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 63.46% |
| Precision | 32.31% |
| Recall | 71.74% |
| F1-score | 44.55% |
| ROC-AUC | 0.7211 |

The model demonstrates modest discrimination between attended and missed appointments. The selected threshold prioritises no-show detection while accepting additional false positives.

## 6. Key Findings

- The overall historical appointment no-show rate was 20.19%.
- Waiting days was the dominant predictor in the fitted Decision Tree.
- At the selected threshold, the model identified 71.74% of actual no-show appointments.
- Model predictions support follow-up prioritisation rather than automatic appointment cancellation.


## 7. Streamlit Application

The deployed application provides three main modules:

### Individual Appointment Prediction
- Interactive appointment information input
- Estimated no-show probability
- Follow-up priority recommendation

### Batch Appointment Prediction
- Downloadable CSV input template
- Reproducible sample of 100 synthetic appointments
- CSV upload and input validation
- Prioritised appointment follow-up worklist
- Interactive threshold simulator for workload planning
- Downloadable prediction results

### Model Performance
- Model evaluation metrics
- Feature importance
- Confusion matrix
- ROC curve
- Threshold sensitivity analysis
- Model information and deployment limitations

**Live Application:**

https://patient-appointment-noshow-prediction.streamlit.app/

## 8. Technologies

- Python
- Pandas
- Scikit-learn
- Joblib
- Altair
- Matplotlib
- Streamlit
- GitHub
- Microsoft Power BI

## 9. Project Structure

```text
patient-appointment-noshow-prediction/
├── README.md
├── MAXD5213_Individual_Project_NoShow_Prediction.ipynb
└── noshow_project_files/
    ├── app.py
    ├── requirements.txt
    ├── noshow_model.joblib
    ├── model_metrics.csv
    ├── confusion_matrix.csv
    ├── feature_importance.csv
    ├── roc_curve.csv
    └── threshold_sensitivity.csv
```

## 10. Running the Application Locally

```bash
cd noshow_project_files
python -m pip install -r requirements.txt
streamlit run app.py
```

## 11. Limitations and Ethical Considerations

This application is an academic proof of concept based on historical Brazilian appointment data.

- Model probabilities are uncalibrated.
- Performance has not been validated using Malaysian hospital data.
- The model should support human decision-making, not replace it.
- Predictions must not be used to deny healthcare access or automatically cancel appointments.
- Further local validation and fairness evaluation are required before production deployment.

## 12. AI Usage Disclosure

ChatGPT and Claude were used to assist with project planning, code adaptation, troubleshooting, user interface development and documentation. Model evaluation results were reproduced in Google Colab, and the application was tested by the project author.

## 13. Author

**Norarmiza binti Arsad**  
Matric No: M152520006  
Master of Technology (Data Science and Analytics)  
Universiti Teknikal Malaysia Melaka (UTeM)

**Course:** MAXD5213 — Special Topics in Applied Data Science  
**Assessment:** Individual Project — Demonstrate Results to Stakeholders

## Acknowledgements

Acknowledgement is given to the Medical Appointment No Shows dataset provider on Kaggle and the open-source libraries used in this project.
