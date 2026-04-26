import uuid
from graph.graph_builder import build_graph
from database.connection import close_connection

def main():
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {
        "configurable": {
            "thread_id": thread_id,
            "user_id": "SU001",  # change to any existing user id from ServiceUser
        }
    }

    print("Shopping Mall Agent System ready. Type 'quit' to exit.")
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["quit", "exit"]:
            break
        events = graph.stream(
            {"messages": ("user", user_input)},
            config,
            stream_mode="values"
        )
        for event in events:
            event["messages"][-1].pretty_print()

    close_connection()
    print("Goodbye!")

if __name__ == "__main__":
    main()