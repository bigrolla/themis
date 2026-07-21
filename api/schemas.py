from pydantic import BaseModel, Field


class LoanApplication(BaseModel):
    LIMIT_BAL: float = Field(..., gt=0, description="Credit limit (NT$)")
    SEX: int = Field(..., ge=1, le=2, description="1=male, 2=female")
    EDUCATION: int = Field(..., ge=0, le=6, description="1=grad school, 2=university, 3=high school, 4=others")
    MARRIAGE: int = Field(..., ge=0, le=3, description="1=married, 2=single, 3=others")
    AGE: int = Field(..., ge=18, le=100)
    PAY_0: int = Field(..., ge=-2, le=9, description="Most recent month's repayment status")
    PAY_2: int = Field(..., ge=-2, le=9)
    PAY_3: int = Field(..., ge=-2, le=9)
    PAY_4: int = Field(..., ge=-2, le=9)
    PAY_5: int = Field(..., ge=-2, le=9)
    PAY_6: int = Field(..., ge=-2, le=9)
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(..., ge=0)
    PAY_AMT2: float = Field(..., ge=0)
    PAY_AMT3: float = Field(..., ge=0)
    PAY_AMT4: float = Field(..., ge=0)
    PAY_AMT5: float = Field(..., ge=0)
    PAY_AMT6: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "LIMIT_BAL": 50000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 37,
                "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
                "BILL_AMT1": 46990, "BILL_AMT2": 48233, "BILL_AMT3": 49291,
                "BILL_AMT4": 28314, "BILL_AMT5": 28959, "BILL_AMT6": 29547,
                "PAY_AMT1": 2000, "PAY_AMT2": 2019, "PAY_AMT3": 1200,
                "PAY_AMT4": 1100, "PAY_AMT5": 1069, "PAY_AMT6": 1000,
            }
        }
    }


class PredictionResponse(BaseModel):
    default_probability: float
    decision: str
    threshold_used: float
    model_version: str
