import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
import numpy as np

#Import the csv file using pandas and describe the dataset to understand the features and target variables.
df = pd.read_csv("data/titanic.csv")
print("Tells the shapeof my dataset",df.shape)
print(df.info())
print(df.describe())

# Check whether the dataset or the features are free from null or error values.
print("How many null values in age column",df['Age'].isnull().sum())
print("To describe the age column",df['Age'].describe())


# Observer how can we fill the missing values. 
print(df.groupby("Pclass")["Age"].describe())
print(df.groupby("Sex")["Age"].describe())


#Combining Age, Sex and Pclass
print("Combining Age, Sex and Pclass")
print(df.groupby(["Pclass", "Sex"])["Age"].describe())
# Now we need tofind the missing ages of the people based on sex as well as Pclass
print("Missing age in each group:")
print(df.groupby(["Pclass", "Sex"])["Age"].apply(lambda x: x.isnull().sum()))

# Seperate test and train data and then we can impute the missing values based on the mean of each group. 
X = df.drop("Survived", axis=1)
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,stratify=y, random_state=42)

#PreProcessing the data to fill the missing values in the age column based on the mean of each group.
def fill_missing_age(row, sex, pclass):
    if pd.isnull(row['Age']):
        estimated_age  = X_train.groupby(['Pclass', 'Sex'])['Age'].mean().loc[(pclass, sex)]
        return estimated_age
    return row['Age']

for index, row in X_train.iterrows():
    if pd.isnull(row['Age']):
        X_train.at[index, 'Age'] = fill_missing_age(row, X_train.at[index,'Sex'], X_train.at[index,'Pclass'])

print("After preprocessing the data ",X_train["Age"].isnull().sum())
age_means = X_train.groupby(["Pclass", "Sex"])["Age"].mean()

# Need to fill the missing values in the test data based on the mean of each group from the training data.
def fill_test_data(row, sex, pclass):
    if pd.isnull(row['Age']):
        estimated_age = age_means[(pclass,sex)]
        return estimated_age
    return row['Age']

for(index, row) in X_test.iterrows():
    if pd.isnull(row['Age']):
        X_test.at[index, 'Age'] = fill_test_data(row, X_test.at[index,'Sex'], X_test.at[index,'Pclass'])

print("After preprocessing the test data", X_test["Age"].isnull().sum())

# Now we encode the values of male and female to 0 and 1 

X_train["Sex"] = X_train["Sex"].map({
    "male": 0,
    "female": 1
})


X_test["Sex"] = X_test["Sex"].map({
    "male": 0,
    "female": 1
})

print("Checking",X_train["Sex"].unique())


# Now we need to encode the embark from C,Q,S to some numerical values  
print(X_train["Embarked"].isnull().sum())
print("Need to check how many distinct ports are there ", X_train["Embarked"].unique())
print(X_train[X_train["Embarked"].isnull()])

print(X_train["Embarked"].mode())


def fill_missing_embark(row):
    if(pd.isnull(row["Embarked"])):
        estimated_embarked = X_train["Embarked"].mode()
        return estimated_embarked.iloc[0]
    return row["Embarked"]

for index,row in X_train.iterrows():
    if(pd.isnull(row["Embarked"])):
        X_train.at[index, "Embarked"] = fill_missing_embark(row)

for index,row in X_test.iterrows():
    if(pd.isnull(row["Embarked"])):
        X_test.at[index, "Embarked"] = fill_missing_embark(row)

print("To check is there any missing values in embarked" ,X_train["Embarked"].isnull().sum())
print("To check is there any missing values in embarked" ,X_test["Embarked"].isnull().sum())


encoder = OneHotEncoder()
encoder.fit(X_train[["Embarked"]])
# encoded_data = encoder.transform(X_train[["Embarked"]])
encoded_data = pd.DataFrame(
    encoder.transform(X_train[["Embarked"]]).toarray(),
    columns=encoder.get_feature_names_out(["Embarked"]),
    index=X_train.index
)
encoded_test_data = pd.DataFrame(
    encoder.transform(X_test[["Embarked"]]).toarray(),
    columns=encoder.get_feature_names_out(["Embarked"]),
    index=X_test.index
)
# encoded_test_data = encoder.transform(X_test[["Embarked"]])
X_train = pd.concat([X_train,encoded_data], axis=1)
X_test = pd.concat([X_test,encoded_test_data],axis =1)

# Need to check the missing values of Cabin 

print(X_train["Cabin"].isnull().sum())


# Need to checkwhether we can keep SibSp as a feature or not
print("This tells the relation between SibSp with Survived one")
print(df.groupby("SibSp")["Survived"].sum())
# print(df.groupby("SibSp").sum())
print(df.groupby("SibSp")["Survived"].mean())

print(df.groupby(["SibSp", "Sex"])["Survived"].mean())
print(df.groupby(["SibSp","Parch","Sex"])["Survived"].mean())

# to find the relation between fare and Survived or not

df["FareRange"] = pd.cut(
    df["Fare"],
    bins=[0, 10, 20, 50, 100, 600]
)
print(df.groupby("FareRange")["Survived"].mean())


#Model 1
model = LogisticRegression(max_iter=5000)
# Remove columns that we decided not to use
X_train = X_train.drop(["PassengerId", "Name", "Ticket", "Cabin", "Embarked","Fare"], axis=1)
X_test = X_test.drop(["PassengerId", "Name", "Ticket", "Cabin", "Embarked","Fare"], axis=1)

#Feature Scalar
scaler = StandardScaler()
print("COLUMNS:")
print(X_train.columns)

print("\nDTYPES:")
print(X_train.dtypes)

print("\nNULLS:")
print(X_train.isnull().sum())

print("\nDUPLICATE COLUMNS:")
print(X_train.columns[X_train.columns.duplicated()])

print("\nSHAPE:")
print(X_train.shape)
print("\nFEATURE VALUES:")
print(X_train.describe())
print(X_train.std())
print(X_train.head())
print(X_test.head())
scaler.fit(X_train)

X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Checking is there any null values")


print("NaN:", np.isnan(X_train_scaled).sum())
print("Infinity:", np.isinf(X_train_scaled).sum())

print("Max:", np.max(X_train_scaled))
print("Min:", np.min(X_train_scaled))
X_train_scaled_df = pd.DataFrame(
    X_train_scaled,
    columns=X_train.columns,
    index=X_train.index
)

print(X_train_scaled_df.max().sort_values(ascending=False))

print(X_train_scaled_df.loc[
    X_train_scaled_df.max(axis=1).idxmax()
])
# Create the Logistic Regression model


# Train the model
print(X_train_scaled.dtype)
print(X_train_scaled.shape)
print(y_train.dtype)
print(np.isnan(X_train_scaled).any())
print(np.isinf(X_train_scaled).any())
print("Training data being passed to model:")
print(type(X_train_scaled))
print(X_train_scaled.shape)
print(np.isnan(X_train_scaled).sum())
print(np.isinf(X_train_scaled).sum())
print(np.max(np.abs(X_train_scaled)))
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("Classification Report:")
print(classification_report(y_test, y_pred))

#Printing Weightage matrix
print("Printing weightage matrix and intercept ")
print(model.coef_)
print(model.intercept_)