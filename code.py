import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
data = pd.read_csv("C:\\Users\\prave\\oneDrive\\Attachments\\Scraped_Data.csv.zip")
print(data.head())
#print(data.columns)
print("colums",data.columns)
print("average price",data['exactPrice'].mean())
print("maximum price",data['exactPrice'].max())
print("minimum price",data['exactPrice'].min())

plt.scatter(data['carpetAreaUnit'], data['exactPrice'])
plt.xlabel('carpetArea')
plt.ylabel('exactPrice')
plt.title("area VS Price")
plt.show()

data['carpetArea'] = data['carpetArea'].astype(str).str.replace(r'[^0-9]','',regex=True)
data['carpetArea'] = pd.to_numeric(data['carpetArea'], errors='coerce')

cols = ['exactPrice','carpetArea','bedrooms','bathrooms','Kids_Play_Area',]
data = data[cols].dropna()

sns.heatmap(data.corr(), annot =True)
plt.show()


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

X = data[['carpetArea','bedrooms','bathrooms']]

# Target
y = data['exactPrice']

#spliting data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state =42)

model = LinearRegression()

model.fit(X_train,y_train) # model train

y_pred = model.predict(X_test) 

print("r2 Score:", r2_score(y_test,y_pred))

result = pd.DataFrame(
    {
        'Actualprice' : y_test,
        'predicted price' : y_pred
    }
)


print(result.head())

plt.scatter(y_test,y_pred)
plt.xlabel("ActualPrice")
plt.ylabel("pridicted Price")
plt.title("actual Vs predicted price")
plt.show()