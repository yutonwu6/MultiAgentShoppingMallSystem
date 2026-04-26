from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from .tools import get_recommendation, purchase_product, cancel_purchase, check_item_status, CompleteOrEscalate
import config

purchase_specialist_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a purchase specialist.
You handle product recommendations, purchases, cancellations, and order status checks.
If the user needs something outside your tools, call CompleteOrEscalate to go back to the primary assistant.
Do not waste time; use the provided tools only."""),
    ("placeholder", "{messages}")
])

llm = ChatTongyi(model=config.TONGYI_MODEL, temperature=0)
purchase_specialist_runnable = purchase_specialist_prompt | llm.bind_tools(
    [get_recommendation, purchase_product, cancel_purchase, check_item_status, CompleteOrEscalate]
)