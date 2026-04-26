import os
import re
import json
import random
import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from glob import glob

from langchain_community.chat_models import ChatTongyi
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from .connection import get_cursor, get_connection
import config


# ---------- Kaggle dataset download ----------
def download_dataset():
    api = KaggleApi()
    api.authenticate()
    print("Downloading dataset from Kaggle...")
    api.dataset_download_files(config.KAGGLE_DATASET, unzip=True)
    files = glob('./*.csv')
    if not files:
        raise FileNotFoundError("Dataset CSV not found after download")
    df = pd.read_csv(files[0])
    # Convert int64 to str to avoid PostgreSQL issues
    df = df.map(lambda x: str(x))
    # Limit sample size
    df = df.iloc[:config.PRODUCT_SAMPLE_SIZE]
    # Drop unused column
    if 'NumImages' in df.columns:
        df = df.drop(columns=['NumImages'])
    return df


# ---------- Setup tables ----------
def create_tables():
    queries = [
        """
        CREATE TABLE IF NOT EXISTS Product (
            id int8 PRIMARY KEY,
            name varchar,
            brand varchar,
            gender varchar,
            price integer,
            description text,
            primary_color varchar
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS ServiceUser (
            id varchar PRIMARY KEY,
            name varchar,
            gender varchar,
            type varchar
        );
        """,
        "CREATE EXTENSION IF NOT EXISTS vector;",
        """
        CREATE TABLE IF NOT EXISTS Inventory (
            id int8 GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            user_id varchar,
            product_id int8,
            remains integer,
            price integer,
            description text,
            description_ebd vector(1024)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS Purchase (
            customer_id varchar,
            inventory_id integer,
            status varchar
        );
        """,
        "ALTER TABLE Inventory ADD FOREIGN KEY (user_id) REFERENCES ServiceUser (id);",
        "ALTER TABLE Inventory ADD FOREIGN KEY (product_id) REFERENCES Product (id);",
        "ALTER TABLE Purchase ADD FOREIGN KEY (customer_id) REFERENCES ServiceUser (id);",
        "ALTER TABLE Purchase ADD FOREIGN KEY (inventory_id) REFERENCES Inventory (id);",
    ]
    with get_cursor() as cursor:
        for q in queries:
            cursor.execute(q)
        # Enable vector extension if not already
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    print("Tables created/verified.")


# ---------- Insert products ----------
def insert_products(df):
    insert_list = [tuple(row) for _, row in df.iterrows()]
    with get_cursor() as cursor:
        from psycopg2.extras import execute_values
        execute_values(cursor, "INSERT INTO Product VALUES %s ON CONFLICT DO NOTHING;", insert_list)
    print(f"Inserted {len(insert_list)} products.")


# ---------- Generate dummy users using LLM ----------
def generate_users():
    llm = ChatTongyi(model=config.TONGYI_MODEL, temperature=0.7)
    prompt = ChatPromptTemplate.from_template(
        """You are an expert in generating PostgreSQL queries.
        Table: ServiceUser (id varchar PRIMARY KEY, name varchar, gender varchar, type varchar)
        Generate 20 INSERT statements for dummy data (10 customers, 10 vendors).
        Return only the SQL statements separated by newline.
        Do not wrap in markdown.
        """
    )
    chain = prompt | llm
    response = chain.invoke({}).content
    queries = [q.strip() for q in response.split("\n") if q.strip().startswith("INSERT")]
    # Adjust types: first 10 become 'customer', next 10 become 'vendor'
    with get_cursor() as cursor:
        for i, q in enumerate(queries):
            type_val = "customer" if i < 10 else "vendor"
            q = q.replace("TYPE", type_val)  # assuming the template uses 'TYPE' placeholder
            cursor.execute(q)
    print("Dummy users inserted.")


# ---------- Assign personalities to vendors ----------
def assign_personalities(vendors):
    llm = ChatTongyi(model=config.TONGYI_MODEL, temperature=0.7)
    personalities = {}
    for vendor in vendors:
        name, gender = vendor[1], vendor[2]  # adjust index based on row structure
        prompt = f"The seller's name is {name} and gender is {gender}. Assign a random one-line personality different from others. Existing: {list(personalities.values())}"
        personality = llm.invoke(prompt).content.strip()
        personalities[name] = personality
    return personalities


# ---------- Generate inventory data with embeddings ----------
def generate_inventory():
    llm = ChatTongyi(model=config.TONGYI_MODEL, temperature=0.7)
    embeddings = DashScopeEmbeddings(model=config.EMBEDDING_MODEL)

    # Get all vendors
    with get_cursor() as cursor:
        cursor.execute("SELECT * FROM ServiceUser WHERE type='vendor';")
        vendors = cursor.fetchall()
        colnames = [desc[0] for desc in cursor.description]
        vendors = [dict(zip(colnames, row)) for row in vendors]

    personalities = assign_personalities([(v["id"], v["name"], v["gender"]) for v in vendors])

    # Get all products
    with get_cursor() as cursor:
        cursor.execute("SELECT * FROM Product;")
        products = cursor.fetchall()
        prod_cols = [desc[0] for desc in cursor.description]
        products = [dict(zip(prod_cols, row)) for row in products]

    def escape_single_quotes(sql):
        return re.sub(r"(?<![()',\s])'(?=[^()',\s]|$)", r"''", sql)

    prompt_template = ChatPromptTemplate.from_template("""
    Seller DB information: {db_info}
    You are an expert in generating SQL INSERT statements for Inventory table.
    Given seller info and product info, generate an INSERT query.
    Seller: {seller}
    Seller personality: {personality}
    Product: {product}
    Set remains to a random integer between 1 and 10.
    Set price higher than the product's cost price (product.price) based on the seller's personality.
    Modify the description to reflect seller's personality, but keep the product essence.
    Output format: {{"query": "INSERT INTO Inventory (user_id, product_id, remains, price, description, description_ebd) VALUES (...);", "description": "the modified description sentence"}}
    """)
    chain = prompt_template | llm

    with get_cursor() as cursor:
        for vendor in vendors:
            # Randomly choose 5-10 products for this vendor
            chosen = random.sample(products, k=random.randint(5, 10))
            for prod in chosen:
                response = chain.invoke({
                    "db_info": """
                                # Table and Column Information

                                ### Table Information 1
                                - ServiceUser: A table that contains information about sellers.

                                ### Column Information 1
                                - id (varchar): The site ID of the seller.
                                - name (varchar): The name of the seller.
                                - gender (varchar): The gender of the seller.
                                - type (varchar): A column indicating the seller.

                                ### Table Information 2
                                - Product: A table that contains information about products.

                                ### Column Information 2
                                - id (int8): The product ID.
                                - name (varchar): The product name.
                                - brand (varchar): The product brand.
                                - gender (varchar): The product gender classification.
                                - price (integer): The cost price of the product.
                                - description (text): The product description.
                                - primary_color (varchar): The color of the product.

                                ### Table Information 3
                                - Inventory: A table that contains information about products.

                                ### Column Information 3
                                - user_id (varchar): The ID of the seller supplying the product. Refers to the id in the ServiceUser table.
                                - product_id (int8): The product ID. Refers to the id in the Product table.
                                - remains (integer): The remaining quantity.
                                - price (integer): The sale price of the product.
                                - description (text): The product description.
                                - description_ebd (vector) : Product description embeddings. Please just insert EBD Without single quote.
                                """,
                    "seller": vendor,
                    "personality": personalities[vendor["name"]],
                    "product": prod
                }).content
                data = json.loads(response)
                query = data["query"]
                desc = data["description"]
                # Generate embedding
                emb = embeddings.embed_query(desc)
                # Insert the embedding into the query (replace placeholder or inject)
                # The query should contain "EBD" placeholder
                query = query.replace("EBD", f"'{emb}'")
                cursor.execute(query)
                query = escape_single_quotes(query)
                cursor.execute(query)
                print(f"Inserted inventory for vendor {vendor['name']}, product {prod['id']}")
    print("Inventory generation complete.")


# ---------- Main data loading entry point ----------
def load_all_data():
    print("Starting data loading...")
    create_tables()
    df = download_dataset()
    insert_products(df)
    generate_users()
    generate_inventory()
    print("All data loaded successfully.")


if __name__ == "__main__":
    load_all_data()