import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns



def student_assessment_prep(studentAssessment: pd.DataFrame) -> pd.DataFrame:
    column_listSA = [
        'id_assessment',
        'id_student',
        'date_submitted',
        'is_banked',
        'score',
    ]

    print("\nMissing values before drop per column:")
    print(studentAssessment.isnull().sum())

    # Convert columns to numeric   
    studentAssessment[column_listSA] = studentAssessment[column_listSA].apply(pd.to_numeric, errors='coerce')

    # Remove rows with is_banked == 1 and remove is_banked column
    studentAssessment = studentAssessment[studentAssessment["is_banked"] == 0]
    studentAssessment = studentAssessment.drop(columns=["is_banked"])

    # Remove duplicate rows if applicable
    studentAssessment = studentAssessment.drop_duplicates()

    df = studentAssessment.dropna(subset=['score'])  # Remove rows with missing scores

    print("\nMissing values after drop per column:")
    print(df.isnull().sum())

    # Drop outliers for Date Submitted
    studentAssessment = studentAssessment[studentAssessment["date_submitted"] <= 350]

    return studentAssessment


    #train_df, test_df = split_train_test(df)

    #train_df = standardise_column(df, 'score')
    #train_df = standardise_column(df, 'date_submitted')
    #export_dataframe_to_csv(train_df, 'studentAssessmentCleanTrain.csv')


    #test_df = standardise_column(df, 'score')
    #test_df = standardise_column(df, 'date_submitted')
    #export_dataframe_to_csv(test_df, 'studentAssessmentCleanTest.csv')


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

if __name__ == "__main__":
    studentAssessment = pd.read_csv('../data/raw_data/studentAssessment.csv')
    #student_assessment_visualisations(studentAssessment)
    studentAssessment_preprocessed = student_assessment_prep(studentAssessment)
    studentAssessment_preprocessed.to_csv('../data/preprocessed_data/studentAssessment_preprocessed.csv', index=False)
