from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from predictor import predict_gender, MODEL_FEATURES

app = FastAPI(title="Gender Prediction API", version="1.0.0")

# CORS — allow all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "Gender Prediction API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/features")
def get_features():
    """Returns the list of feature names the model expects."""
    return {"features": MODEL_FEATURES}


@app.post("/predict")
async def predict(request: Request):
    try:
        body = await request.json()
        result = predict_gender(body)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
