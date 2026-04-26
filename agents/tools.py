from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from typing import Annotated, Literal
from langchain_core.runnables.config import RunnableConfig
from database.connection import get_cursor
from database.models import User
import config

embeddings = DashScopeEmbeddings(model=config.EMBEDDING_MODEL)

# ---------- Primary assistant tools ----------
@tool
def check_validation(config: RunnableConfig) -> User:
    """Verify user ID exists in ServiceUser table."""
    user_id = config["configurable"]["user_id"]
    with get_cursor() as cursor:
        cursor.execute("SELECT * FROM ServiceUser WHERE id = %s;", (user_id,))
        row = cursor.fetchone()
        if not row:
            return None
        colnames = [desc[0] for desc in cursor.description]
        return User(**dict(zip(colnames, row)))

# ---------- Purchase specialist tools ----------
@tool
def get_recommendation(query: Annotated[str, "User's query text"],
                       color: Annotated[str, "Desired color, or None"] = None,
                       count: Annotated[int, "Number of recommendations"] = 5) -> list:
    """Recommend products based on semantic similarity."""
    sql = """
        SELECT p.name, p.brand, p.gender, i.price, i.description
        FROM inventory i
        JOIN product p ON p.id = i.product_id
        WHERE 1=1
    """
    if color and color != "None":
        sql += f" AND REPLACE(LOWER(p.primary_color), ' ', '') = REPLACE(LOWER('{color}'), ' ', '')"
    query_embedding = embeddings.embed_query(query)
    sql += f" ORDER BY i.description_ebd <=> '{query_embedding}' LIMIT {count};"
    with get_cursor() as cursor:
        cursor.execute(sql)
        rows = cursor.fetchall()
    return rows

@tool
def purchase_product(inventory_id: Annotated[str, "Inventory ID"],
                     config: RunnableConfig) -> str:
    """Purchase a product (insert into Purchase table)."""
    customer_id = config["configurable"]["user_id"]
    try:
        with get_cursor() as cursor:
            cursor.execute(
                "INSERT INTO Purchase (customer_id, inventory_id, status) VALUES (%s, %s, 'Pre-dispatch');",
                (customer_id, inventory_id)
            )
        return "Purchase completed successfully."
    except Exception as e:
        return f"Purchase failed: {e}"

@tool
def cancel_purchase(inventory_id: Annotated[str, "Inventory ID"],
                    config: RunnableConfig) -> str:
    """Cancel a purchase if still in Pre-dispatch status."""
    customer_id = config["configurable"]["user_id"]
    try:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE Purchase SET status = 'Cancelled' WHERE customer_id = %s AND inventory_id = %s AND status = 'Pre-dispatch';",
                (customer_id, inventory_id)
            )
        return "Cancellation successful."
    except Exception as e:
        return f"Cancellation failed: {e}"

@tool
def check_item_status(config: RunnableConfig) -> list:
    """Get purchase history for the customer."""
    customer_id = config["configurable"]["user_id"]
    with get_cursor() as cursor:
        cursor.execute(
            "SELECT inventory_id, status FROM Purchase WHERE customer_id = %s;",
            (customer_id,)
        )
        return cursor.fetchall()

# ---------- Sales specialist tools ----------
@tool
def check_sales_record(config: RunnableConfig) -> list:
    """Get sales records for the vendor (items sold)."""
    vendor_id = config["configurable"]["user_id"]
    with get_cursor() as cursor:
        cursor.execute("""
            SELECT p.customer_id, i.product_id, p.status
            FROM Purchase p
            JOIN Inventory i ON i.id = p.inventory_id
            WHERE i.user_id = %s;
        """, (vendor_id,))
        return cursor.fetchall()

@tool
def restock(product_id: Annotated[str, "Product ID"],
            count: Annotated[int, "Quantity to add"],
            config: RunnableConfig) -> str:
    """Increase inventory remains for a product owned by the vendor."""
    vendor_id = config["configurable"]["user_id"]
    try:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE Inventory SET remains = remains + %s WHERE user_id = %s AND product_id = %s;",
                (count, vendor_id, product_id)
            )
        return "Stock replenished."
    except Exception as e:
        return f"Restock failed: {e}"

@tool
def update_item_status(inventory_id: Annotated[str, "Inventory ID"],
                       status: Annotated[Literal["In transit", "Delivered", "Cancelled"], "New status"]) -> str:
    """Update shipment status of a purchased item (vendor action)."""
    try:
        with get_cursor() as cursor:
            cursor.execute(
                "UPDATE Purchase SET status = %s WHERE inventory_id = %s;",
                (status, inventory_id)
            )
        return "Status updated."
    except Exception as e:
        return f"Update failed: {e}"

# ---------- Escalation tool ----------
class CompleteOrEscalate(BaseModel):
    """Tool to signal task completion or escalation back to primary assistant."""
    cancel: bool = True
    reason: str

    class Config:
        json_schema_extra = {
            "example": {"cancel": True, "reason": "User changed their mind."}
        }

# ---------- Delegation tools ----------
class ToPurchaseSpecialistAssistant(BaseModel):
    """Delegate to purchase specialist."""
    request: str = Field(description="Request for purchase specialist.")

class ToSalesSpecialistAssistant(BaseModel):
    """Delegate to sales specialist."""
    request: str = Field(description="Request for sales specialist.")