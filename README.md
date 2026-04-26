# Multi-Agent Shopping Mall System

This project is a modular implementation of the LangChain Multi-Agent Shopping Mall System tutorial.

It demonstrates a hierarchical multi-agent system with:
- A **primary assistant** that handles login validation and task delegation.
- A **purchase specialist** that helps customers with product recommendations, purchases, cancellations, and order status.
- A **sales specialist** that helps vendors with sales history, restocking, and shipment status updates.

## Setup

1. Create a virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   
2. Copy **.env.example** to **.env** and fill in your API keys (DashScope, LangSmith, etc.).

3. Start a PostgreSQL database with pgvector extension (using Docker):
    ```bash
   docker run --name pgvector -e POSTGRES_PASSWORD=postgres -e POSTGRES_USER=postgres -e POSTGRES_DB=postgres -p 5432:5432 -d ankane/pgvector

4. Run the data preparation script (downloads Kaggle dataset, creates tables, inserts products and dummy users, generates embeddings).  
This step may take several minutes.
    ```bash
    python -m database.data_loader

5. Run the main application:
    ```bash
    python main.py
   
## Usage
The main script will start an interactive loop. You can ask for product recommendations, make purchases, check order status (as a customer), or check sales history, restock items, update status (as a vendor).   
The agent system will automatically delegate to the appropriate specialist based on your user type and request.

## Project Structure
- **config.py** – environment variables and global settings.

- **database/** – PostgreSQL connection, table definitions, data loading, embedding generation.

- **agents/** – tool definitions and agent runnables for each role.

- **graph/** – LangGraph state definition and graph construction.

- **main.py** – entry point for running the interactive service.

## Notes
- The **kaggle** dataset is downloaded automatically the first time you run **data_loader**.

- Dummy users (10 customers, 10 vendors) are generated using qwen-plus.

- Product descriptions are enriched with vendor personalities to create unique embeddings.

## Reference
- [MultiAgentShoppingMallSystem (LangChain-OpenTutorial)](https://github.com/LangChain-OpenTutorial/LangChain-OpenTutorial/blob/main/19-Cookbook/07-Agent/16-MultiAgentShoppingMallSystem.ipynb)