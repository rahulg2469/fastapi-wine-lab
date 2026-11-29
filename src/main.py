"""FastAPI service for the Wine classifier."""
import logging
import time
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from src.predict import WineModel

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger("wine_api")

wine_model = WineModel()

# First sample of the Wine dataset (a class_0 wine), used to pre-fill /docs.
EXAMPLE = {
    "alcohol": 14.23, "malic_acid": 1.71, "ash": 2.43, "alcalinity_of_ash": 15.6,
    "magnesium": 127.0, "total_phenols": 2.8, "flavanoids": 3.06,
    "nonflavanoid_phenols": 0.28, "proanthocyanins": 2.29, "color_intensity": 5.64,
    "hue": 1.04, "od280_od315_of_diluted_wines": 3.92, "proline": 1065.0,
}


# ---------- Schemas ----------
class WineData(BaseModel):
    """13 chemical measurements of one wine. Field order matches training order."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE]})

    alcohol: float = Field(..., gt=0, le=20)
    malic_acid: float = Field(..., ge=0, le=10)
    ash: float = Field(..., ge=0, le=5)
    alcalinity_of_ash: float = Field(..., ge=0, le=50)
    magnesium: float = Field(..., ge=0, le=300)
    total_phenols: float = Field(..., ge=0, le=10)
    flavanoids: float = Field(..., ge=0, le=10)
    nonflavanoid_phenols: float = Field(..., ge=0, le=2)
    proanthocyanins: float = Field(..., ge=0, le=10)
    color_intensity: float = Field(..., ge=0, le=20)
    hue: float = Field(..., ge=0, le=3)
    # The dataset calls this "od280/od315_of_diluted_wines"; "/" isn't valid in a Python name.
    od280_od315_of_diluted_wines: float = Field(..., ge=0, le=6)
    proline: float = Field(..., ge=0, le=3000)


FEATURE_FIELDS = list(WineData.model_fields)  # declaration order = training order


class Prediction(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    probabilities: Dict[str, float]
    warnings: List[str] = Field(default_factory=list)


class BatchRequest(BaseModel):
    samples: List[WineData] = Field(..., min_length=1, max_length=100)


class BatchResponse(BaseModel):
    count: int
    predictions: List[Prediction]


# ---------- Helpers ----------
def to_row(sample: WineData) -> List[float]:
    return [getattr(sample, f) for f in FEATURE_FIELDS]


def range_warnings(sample: WineData, model: WineModel) -> List[str]:
    """Flag values that pass validation but fall outside the training data's range."""
    ranges = model.metrics.get("feature_ranges", {})
    names = model.metrics.get("feature_names", FEATURE_FIELDS)
    warnings = []
    for field, name in zip(FEATURE_FIELDS, names):
        r = ranges.get(name)
        value = getattr(sample, field)
        if r and not (r["min"] <= value <= r["max"]):
            warnings.append(
                f"{field}={value} is outside the training range [{r['min']}, {r['max']}]"
            )
    return warnings


def get_model() -> WineModel:
    if not wine_model.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run: python -m src.train, then restart the server.",
        )
    return wine_model


# ---------- App ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        wine_model.load()
        logger.info("Model loaded from %s", wine_model.model_path)
    except FileNotFoundError as e:
        # Keep the server up so /health can report the problem.
        logger.error(str(e))
    yield


app = FastAPI(
    title="Wine Classifier API",
    description="Serves a StandardScaler + RandomForest model trained on the sklearn Wine dataset.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time"] = f"{ms:.2f}ms"
    logger.info("%s %s -> %s (%.2f ms)",
                request.method, request.url.path, response.status_code, ms)
    return response


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


# ---------- Endpoints ----------
@app.get("/")
def root():
    return {"message": "Wine Classifier API", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    if not wine_model.is_loaded:
        return JSONResponse(status_code=503,
                            content={"status": "unavailable", "model_loaded": False})
    return {"status": "ok", "model_loaded": True}


@app.get("/model/info")
def model_info(model: WineModel = Depends(get_model)):
    m = model.metrics
    top = list(m.get("feature_importances", {}).items())[:5]
    return {
        "model_type": m.get("model_type"),
        "n_estimators": m.get("n_estimators"),
        "cv_accuracy_mean": m.get("cv_accuracy_mean"),
        "test_accuracy": m.get("test_accuracy"),
        "n_train": m.get("n_train"),
        "n_test": m.get("n_test"),
        "features": FEATURE_FIELDS,
        "classes": model.class_names,
        "top_features": [{"feature": f, "importance": v} for f, v in top],
    }


@app.post("/predict", response_model=Prediction)
def predict(sample: WineData, model: WineModel = Depends(get_model)):
    result = model.predict([to_row(sample)])[0]
    result["warnings"] = range_warnings(sample, model)
    return result


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, model: WineModel = Depends(get_model)):
    results = model.predict([to_row(s) for s in batch.samples])
    for sample, result in zip(batch.samples, results):
        result["warnings"] = range_warnings(sample, model)
    return {"count": len(results), "predictions": results}
