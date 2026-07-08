import streamlit as st
import pandas as pd
import pickle

# Load model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)

# Load encoders
with open("label_encoders.pkl", "rb") as file:
    encoders = pickle.load(file)

st.set_page_config(page_title="Employee Attrition Prediction")

st.title("Employee Attrition Prediction using Random Forest")

st.write("Enter Employee Details")

age = st.number_input("Age", min_value=18, max_value=60, value=30)

department = st.selectbox(
    "Department",
    ["Human Resources", "Research & Development", "Sales"]
)

job_role = st.selectbox(
    "Job Role",
    [
        "Human Resources",
        "Laboratory Technician",
        "Manager",
        "Manufacturing Director",
        "Healthcare Representative",
        "Research Director",
        "Research Scientist",
        "Sales Executive",
        "Sales Representative"
    ]
)

monthly_income = st.number_input(
    "Monthly Income",
    min_value=1000,
    max_value=25000,
    value=5000
)

job_satisfaction = st.selectbox(
    "Job Satisfaction",
    [1, 2, 3, 4]
)

overtime = st.selectbox(
    "OverTime",
    ["No", "Yes"]
)

years_at_company = st.number_input(
    "Years At Company",
    min_value=0,
    max_value=40,
    value=5
)

distance_from_home = st.number_input(
    "Distance From Home",
    min_value=1,
    max_value=30,
    value=5
)

education = st.selectbox(
    "Education",
    [1, 2, 3, 4, 5]
)

if st.button("Predict"):

    input_data = pd.DataFrame({
        "Age": [age],
        "Department": [department],
        "JobRole": [job_role],
        "MonthlyIncome": [monthly_income],
        "JobSatisfaction": [job_satisfaction],
        "OverTime": [overtime],
        "YearsAtCompany": [years_at_company],
        "DistanceFromHome": [distance_from_home],
        "Education": [education]
    })

    # Encode categorical columns
    for col in ["Department", "JobRole", "OverTime"]:
        input_data[col] = encoders[col].transform(input_data[col])

    # Predict
    prediction = model.predict(input_data)

    # If Attrition was label-encoded, convert prediction back
    if "Attrition" in encoders:
        prediction = encoders["Attrition"].inverse_transform(prediction)

    if prediction[0] == "Yes":
        st.error("Employee is likely to leave the company.")
    else:
        st.success("Employee is likely to stay in the company.")
