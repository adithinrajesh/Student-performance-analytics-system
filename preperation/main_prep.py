import pandas as pd
from preperation.master_prep import load_csv, displayInfo

# Ibrar
def assessments_prep():
    df = load_csv('assessments.csv')
    displayInfo(df)

def courses_prep():
    df = load_csv('courses.csv')
    displayInfo(df)

def student_assessment_prep():
    df = load_csv('studentAssessment.csv')
    displayInfo(df)

    # Remove rows with missing scores
    df = df.dropna(subset=['score'])

# Adithi
def student_info_prep():
    df = load_csv('student_info.csv')
    displayInfo(df)

def student_registration_prep():
    df = load_csv('student_registration.csv')
    displayInfo(df)

# Saad
def student_vle_prep():
    df = load_csv('student_vle.csv')
    displayInfo(df)

def vle_prep():
    df = load_csv('vle.csv')
    displayInfo(df)