"""
Visualization and overview of the data to guide the data preparation
"""
import pandas as pd
import matplotlib.pyplot as plt

# assessments = pd.read_csv("data/raw_data/assessments.csv")
# courses = pd.read_csv("data/raw_data/courses.csv")
studentAssessment = pd.read_csv("data/raw_data/studentAssessment.csv")
# studentInfo = pd.read_csv("data/raw_data/studentInfo.csv")
# studentRegistration = pd.read_csv("data/raw_data/studentRegistration.csv")
# studentVle = pd.read_csv("data/raw_data/studentVle.csv")
# vle = pd.read_csv("data/raw_data/vle.csv")
#
# # Check that data types are coherent with docs
#
# print("\nassessments Data Types:\n", assessments.dtypes)
# print("\ncourses Data Types:\n", courses.dtypes)
# print("\nstudentAssessment Data Types:\n", studentAssessment.dtypes)
# print("\nstudentInfo Data Types:\n", studentInfo.dtypes)
# print("\nstudentRegistration Data Types:\n", studentRegistration.dtypes)
# print("\nstudentVle Data Types:\n", studentVle.dtypes)
# print("\nvle Data Types:\n", vle.dtypes)
#
# # Check for missing values and shape
#
# print("\nMissing values in assessments:\n", assessments.isna().sum())
# print("Shape of assessments:", assessments.shape)
# print("\nMissing values in courses:\n", courses.isna().sum())
# print("Shape of courses:", courses.shape)
# print("\nMissing values in studentAssessment:\n", studentAssessment.isna().sum())
# print("Shape of studentAssessment:", studentAssessment.shape)
# print("\nMissing values in studentInfo:\n", studentInfo.isna().sum())
# print("Shape of studentInfo:", studentInfo.shape)
# print("\nMissing values in studentRegistration:\n", studentRegistration.isna().sum())
# print("Shape of studentRegistration:", studentRegistration.shape)
# print("\nMissing values in studentVle:\n", studentVle.isna().sum())
# print("Shape of studentVle:", studentVle.shape)
# print("\nMissing values in vle:\n", vle.isna().sum())
# print("Shape of vle:", vle.shape)
#
#
# # Only exam dates are missing in assessments, they are at the end of the last presentation week, as mentioned in the docs
# print("\nRows with missing dates in assessments:\n")
# print(assessments[assessments["date"].isna()])
#
#
# # Check for duplicates
#
# print("\nDuplicates in assessments:", assessments.duplicated().sum())
# print("Duplicates in courses:", courses.duplicated().sum())
# print("Duplicates in studentAssessment:", studentAssessment.duplicated().sum())
# print("Duplicates in studentInfo:", studentInfo.duplicated().sum())
# print("Duplicates in studentRegistration:", studentRegistration.duplicated().sum())
# print("Duplicates in studentVle:", studentVle.duplicated().sum())
# print("Duplicates in vle:", vle.duplicated().sum())
#
#
#
#
# # Basic statistics
#
# print("\nassessments Statistics:\n", assessments.describe(include='all'))
# print("\ncourses Statistics:\n", courses.describe(include='all'))
# print("\nstudentAssessment Statistics:\n", studentAssessment.describe(include='all'))
# print("\nstudentInfo Statistics:\n", studentInfo.describe(include='all'))
# print("\nstudentRegistration Statistics:\n", studentRegistration.describe(include='all'))
# print("\nstudentVle Statistics:\n", studentVle.describe(include='all'))
# print("\nvle Statistics:\n", vle.describe(include='all'))
#
#
#
# # Visualisations to identify outliers and data distribution
#
# # courses
# courses["module_presentation_length"].hist()
# plt.xlabel("length of module presentations")
# plt.ylabel("frequency")
# plt.title("Histogram of length of module presentations")
# plt.show()
# # fine as is, won't need preprocessing

# target variable

# order = ["Distinction", "Pass", "Fail", "Withdrawn"]
# counts = studentInfo["final_result"].value_counts().reindex(order)
#
# total = counts.sum()
# percentages = (counts / total * 100).round(1)
#
# # New colour palette (distinct but professional)
# colors = ["#7b2cbf", "#38b000", "#023047", "#ff006e"]
#
# plt.figure(figsize=(10, 6))
# bars = plt.bar(counts.index, counts.values, color=colors)
#
# # Slightly different wording
# plt.title(f"Final Student Outcome Breakdown (Total = {total:,})", fontsize=14)
# plt.xlabel("Outcome Category")
# plt.ylabel("Student Count")
#
# # reference line (average count per class)
# plt.axhline(counts.mean(), linestyle="--", alpha=0.5)
#
# # Annotate with counts + percentages
# for bar, count, pct in zip(bars, counts.values, percentages.values):
#     plt.text(
#         bar.get_x() + bar.get_width() / 2,
#         bar.get_height() + 250,
#         f"({pct}%)",
#         ha="center",
#         va="bottom",
#         fontsize=10
#     )
#
# plt.tight_layout()
# plt.show()

# studentAssessment score distribution
plt.figure(figsize=(10, 6))
plt.hist(studentAssessment["score"], bins=20, edgecolor="black")

plt.title("Distribution of Assessment Scores")
plt.xlabel("Assessment Score")
plt.ylabel("Number of Submissions")

plt.tight_layout()
plt.show()
# vle
