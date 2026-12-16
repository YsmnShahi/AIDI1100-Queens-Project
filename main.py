import re
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, StringConstraints, field_validator

import inference

NonBlankText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DATE_ERROR = "Enter a valid calendar date in YYYY-MM-DD format."


class PredictionRequest(BaseModel):
    address: NonBlankText
    sale_date: date

    @field_validator("sale_date", mode="before")
    @classmethod
    def validate_sale_date(cls, value: object) -> date:
        if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            raise ValueError(DATE_ERROR)
        try:
            return date.fromisoformat(value)
        except ValueError as error:
            raise ValueError(DATE_ERROR) from error


class PredictionResponse(BaseModel):
    probability_above_median: float = Field(strict=True, ge=0, le=1)
    predicted_class: int = Field(strict=True, ge=0, le=1)
    bbl: str = Field(pattern=r"^4[0-9]{9}$")
    model_version: NonBlankText
    pluto_version: NonBlankText


@asynccontextmanager
async def lifespan(app: FastAPI):
    inference.load_model()
    inference.load_address_lookup()
    yield


app = FastAPI(lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    if request.scope.get("endpoint") is predict:
        messages = {
            ("body", "sale_date"): DATE_ERROR,
            ("body", "address"): "Enter a nonblank Queens address with a house number and street name.",
        }
        for error in exc.errors():
            detail = messages.get(tuple(error["loc"]))
            if detail:
                return JSONResponse(status_code=422, content={"detail": detail})
    return await request_validation_exception_handler(request, exc)


@app.get("/add")
def add(a: int, b: int):
    return {"sum": a + b}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        404: {
            "description": "No matching Queens lot",
            "content": {"application/json": {"example": {
                "detail": "No Queens lot found. Check the house number and street name."
            }}},
        },
        409: {
            "description": "Multiple matching Queens lots",
            "content": {"application/json": {"example": {
                "detail": "Multiple Queens lots match. Verify the tax lot before requesting a prediction."
            }}},
        },
    },
)
def predict(request: PredictionRequest):
    try:
        return inference.predict(request.address, request.sale_date)
    except inference.UnknownAddressError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except inference.AmbiguousAddressError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except inference.UnsupportedPropertyError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    







