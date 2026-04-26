from pydantic import BaseModel
from typing import Optional, Literal

class User(BaseModel):
    id: str
    name: str
    gender: str
    type: Literal["customer", "vendor"]

class Product(BaseModel):
    id: int
    name: str
    brand: str
    gender: str
    price: int
    description: str
    primary_color: str

class Inventory(BaseModel):
    id: int  # identity, auto-generated
    user_id: str
    product_id: int
    remains: int
    price: int
    description: str
    description_ebd: Optional[str] = None  # vector string

class Purchase(BaseModel):
    customer_id: str
    inventory_id: int
    status: Literal["Pre-dispatch", "In transit", "Delivered", "Cancelled"]