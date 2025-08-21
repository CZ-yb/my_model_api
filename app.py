import joblib
from fastapi import FastAPI
from pydantic import BaseModel

# 加载模型
model = joblib.load("model.pkl")

print("模型需要的输入特征数:", model.n_features_in_)


# 定义输入数据格式
class InputData(BaseModel):
    features: list

app = FastAPI()

@app.post("/predict")
def predict(data: InputData):
    prediction = model.predict([data.features])
    return {"prediction": prediction.tolist()}
