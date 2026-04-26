from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from .tools import check_sales_record, restock, update_item_status, CompleteOrEscalate
import config

sales_specialist_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a sales specialist for vendors.
You provide sales history, restocking, and shipment status updates.
If you cannot help, call CompleteOrEscalate to return to primary assistant."""),
    ("placeholder", "{messages}")
])

llm = ChatTongyi(model=config.TONGYI_MODEL, temperature=0)
sales_specialist_runnable = sales_specialist_prompt | llm.bind_tools(
    [check_sales_record, restock, update_item_status, CompleteOrEscalate]
)