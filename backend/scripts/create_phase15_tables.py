import sys
import os

# Point Python to the main backend folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.api.deps import get_db
from app.models.dataset_models import Base, Participant, DatasetAnswer, HumanRating

def init_tables():
    # Grab the database connection
    db_generator = get_db()
    db = next(db_generator)
    engine = db.get_bind()

    # Force PostgreSQL to build the missing tables
    print("Building Phase 15 tables in PostgreSQL...")
    Base.metadata.create_all(bind=engine)
    print("✅ Tables created successfully!")
    
    # Close connection
    try:
        next(db_generator)
    except StopIteration:
        pass

if __name__ == "__main__":
    init_tables()