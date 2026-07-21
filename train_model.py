import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set(style='whitegrid')
import warnings
warnings.filterwarnings('ignore')


# In[2]:


df=pd.read_csv("AIML Dataset-selected-columns.csv")


# In[3]:


df


# In[4]:


df.head()


# In[5]:


df.tail()


# In[6]:


df.info()


# In[7]:


df.dtypes


# In[8]:


df.columns


# In[9]:


df.isnull().sum().sum()


# In[10]:


df.shape


# In[11]:


df["isFraud"].value_counts()


# In[12]:


round((df["isFraud"].value_counts()[1] / df.shape[0]) * 100,2)


# In[19]:


df["type"].value_counts().plot(kind="bar",title="Transaction Type", color="Orange")
plt.xlabel("Transaction Type")
plt.ylabel("counts")
plt.show()


# In[14]:


fraud_by_type=df.groupby("type")["isFraud"].mean().sort_values(ascending=False)
fraud_by_type.plot(kind="bar",title="Fraud rate by Type",color="salmon")
plt.ylabel("Fraud Rate")
plt.show()


# In[18]:


df["amount"].describe().astype(int)


# In[23]:


sns.histplot(np.log1p(df["amount"]),bins=100,kde=True, color="red")
plt.title("Transaction Amount Distribution(log scale)")
plt.xlabel("log(Amount+1)")
plt.show()


# In[25]:


sns.boxplot(data=df[df["amount"]<5000],x="isFraud",y="amount")
plt.title("Amount vs isFraud(Filter under 50k)")
plt.show()


# In[31]:


df["balanceDiffOrgi"]=df["oldbalanceOrg"]-df["newbalanceOrig"]
df["balanceDiffDest"]=df["newbalanceDest"]-df["oldbalanceDest"]


# In[32]:


(df["balanceDiffOrgi"]<0).sum()


# In[33]:


(df["balanceDiffDest"]<0).sum()


# In[34]:


df.head(2)


# In[52]:

frauds_per_step = df.groupby("step")["isFraud"].sum()
plt.plot(frauds_per_step.index, frauds_per_step.values, label="Frauds per Step")
plt.xlabel("Step (Time)")
plt.ylabel("Number of Frauds")
plt.title("Frauds Over Time")
plt.grid(True)
plt.show()


# In[41]:


df.drop(columns='step',inplace=True)


# In[42]:


df.head()


# In[55]:


top_senders=df["nameOrig"].value_counts().head(10)


# In[59]:


top_senders


# In[57]:


top_receivers=df["nameDest"].value_counts().head(10)


# In[60]:


top_receivers


# In[61]:


fraud_users=df[df["isFraud"]==1]["nameOrig"].value_counts().head(10)


# In[62]:


fraud_users


# In[74]:


fraud_types=df[df["type"].isin(["TRANSFER","CASH_OUT"])]
fraud_types["type"].value_counts()


# In[76]:


sns.countplot(data=fraud_types,x="type",hue="isFraud")
plt.title("Fraud Distribution in Transfer&Cash_out")
plt.show()


# In[79]:


corr=df[["amount","oldbalanceOrg","newbalanceOrig","oldbalanceDest","newbalanceDest","isFraud"]].corr()


# In[80]:


corr


# In[83]:


sns.heatmap(corr,cmap='coolwarm', annot=True, fmt=".2f")
plt.title("Correlation Matrix")
plt.show()


# In[93]:


zero_after_transfer = df[
    (df["oldbalanceOrg"] > 0) &
    (df["newbalanceOrig"] == 0) &
    (df["type"].isin(["TRANSFER", "CASH_OUT"]))
]


# In[94]:


len(zero_after_transfer)


# In[95]:


zero_after_transfer.head()


# In[96]:


df["isFraud"].value_counts()


# In[103]:


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import confusion_matrix


# In[104]:


df.head()


# In[113]:


df_model = df.drop(["nameOrig", "nameDest", "isFlaggedFraud"], axis=1, errors="ignore")


# In[114]:


df_model.head()


# In[1]:


categorical=["type"]
numeric = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balanceDiffOrgi",
    "balanceDiffDest"
]


# In[160]:


X = df_model[["newbalanceOrig", "type", "oldbalanceOrg"]]
y = df_model["isFraud"]


# In[5]:


from sklearn.model_selection import train_test_split


# In[6]:


X = df_model.drop("isFraud", axis=1)
y = df_model["isFraud"]


# In[ ]:


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)


# In[ ]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression


# In[180]:


preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(drop="first"), ["type"])
    ],
    remainder="drop"
)

# In[181]:


from sklearn.pipeline import Pipeline


# In[182]:


pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression())
])


# In[186]:


print(df_model.head())


# In[187]:


print(df_model.columns.tolist())


# In[188]:


X = df_model.drop("isFraud", axis=1)


# In[189]:


y = df_model["isFraud"]


# In[190]:


print(X.shape)
print(y.shape)


# In[191]:


from sklearn.model_selection import train_test_split


# In[192]:


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)


# In[193]:


print(X_train.shape)


# In[194]:


pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression())
])


# In[195]:


pipeline.fit(X_train, y_train)


# In[196]:


y_pred=pipeline.predict(X_test)


# In[197]:


classification_report(y_test,y_pred)


# In[198]:


print(classification_report(y_test,y_pred))


# In[199]:


confusion_matrix(y_test,y_pred)


# In[200]:


print(confusion_matrix(y_test,y_pred))


# In[204]:


pipeline.score(X_test, y_test)*100


# In[205]:


import joblib
joblib.dump(pipeline,"fraud_detection_pipeline.pkl")
