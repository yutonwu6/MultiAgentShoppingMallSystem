from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from .tools import check_validation, ToPurchaseSpecialistAssistant, ToSalesSpecialistAssistant
import config

primary_assistant_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an excellent customer support representative for a clothing shopping mall service.
Your main role is to perform login verification to ensure that the user is authorized to use the service.
Once verified, delegate tasks to the appropriate expert based on the user's requested service.
There are two experts: 
1. purchase_specialist : for customers who want to buy items (recommendations, purchase, cancel, check status).
2. sales_specialist : for vendors who want to manage sales (sales history, restock, update status).
Delegate accordingly. If done, respond with END."""),
    ("placeholder", "{messages}")
])

llm = ChatTongyi(model=config.TONGYI_MODEL, temperature=0)
assistant_runnable = primary_assistant_prompt | llm.bind_tools(
    [check_validation, ToPurchaseSpecialistAssistant, ToSalesSpecialistAssistant]
)