from typing import Annotated, Literal, Optional, List
from typing_extensions import TypedDict
from pydantic import BaseModel
from langgraph.graph.message import add_messages
from langchain_core.messages import AnyMessage
from database.models import User

def update_dialog_stack(left: List[str], right: Optional[str]) -> List[str]:
    if right is None:
        return left
    if right == "pop":
        return left[:-1]
    return left + [right]

class State(TypedDict):
    user_info: User
    messages: Annotated[List[AnyMessage], add_messages]
    dialog_state: Annotated[List[Literal["customer", "vendor"]], update_dialog_stack]