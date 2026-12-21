from pydantic import BaseModel
from typing import Optional


class HospitalBase(BaseModel):
    name: str
    address: Optional[str] = None
    city: Optional[str] = None
    description: Optional[str] = None


class HospitalResponse(HospitalBase):
    id: int
    
    model_config = {"from_attributes": True}
