from app.database.app_store import init_tables

if __name__ == "__main__":
    init_tables()
    print("API metadata tables initialized")
