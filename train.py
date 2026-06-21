import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

df = pd.read_csv("gld_price_data.csv")

X = df[['SPX','USO','SLV','EUR/USD']]
y = df['GLD']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

pickle.dump(
    model,
    open("gold_model.pkl","wb")
)

print("Model Saved!")