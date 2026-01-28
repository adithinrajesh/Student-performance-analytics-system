import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from preperation.master_prep import (
    load_csv,
    displayInfo,
    export_dataframe_to_csv,
    standardise_column,
    normalise_column,
    split_train_test)

column_listSA = [
    'id_assessment',
    'id_student',
    'date_submitted',
    'is_banked',
    'score',
]

# Ibrar
def assessments_prep():
    df = load_csv('assessments.csv')
    displayInfo(df)

def courses_prep():
    df = load_csv('courses.csv')
    displayInfo(df)

def student_assessment_prep():
    df = load_csv('studentAssessment.csv')

    # Convert columns to numeric   
    df[column_listSA] = df[column_listSA].apply(pd.to_numeric, errors='coerce')

    # Remove duplicate rows if applicable
    df = df.drop_duplicates()
    displayInfo(df)

    # Drop outliers for Date Submitted
    df = df[df["date_submitted"] <= 350]

    export_dataframe_to_csv(df, 'studentAssessmentClean.csv')


    #train_df, test_df = split_train_test(df)

    #train_df = standardise_column(df, 'score')
    #train_df = standardise_column(df, 'date_submitted')
    #export_dataframe_to_csv(train_df, 'studentAssessmentCleanTrain.csv')


    #test_df = standardise_column(df, 'score')
    #test_df = standardise_column(df, 'date_submitted')
    #export_dataframe_to_csv(test_df, 'studentAssessmentCleanTest.csv')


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






def student_assessment_visualisations(df: pd.DataFrame):
    # Visualisations
    # Date Submitted Histogram
    df["date_submitted"].hist()
    plt.title("Date Submitted Distribution")
    plt.xlabel("Date Submitted")
    plt.ylabel("Day")
    plt.show()

    # Date Submitted Box Plot
    sns.boxplot(x=df["date_submitted"])
    plt.title("Date Submitted Distribution")
    plt.show()

    # Is Banked Bar Chart
    df["is_banked"].value_counts().plot(kind="bar")
    plt.title("Banked Frequency")
    plt.xlabel("Category")
    plt.ylabel("Count")
    plt.show()

    # Score Histogram
    df["score"].hist()
    plt.title("Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Count")
    plt.show()

    # Score Box Plot
    sns.boxplot(x=df["score"])
    plt.title("Score Distribution")
    plt.show()