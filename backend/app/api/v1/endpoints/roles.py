from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api import deps
from app.services.role_service import (
    get_all_canonical_roles,
    search_roles,
)

router = APIRouter()


@router.get("/search", response_model=Dict[str, Any])
def search_role_catalog(
    q: Optional[str] = Query(default=None, description="Search query for role autocomplete"),
    limit: int = Query(default=20, ge=1, le=100, description="Max roles to return"),
    offset: int = Query(default=0, ge=0, description="Pagination offset"),
    db: Session = Depends(deps.get_db),
):
    """
    Search database-backed canonical job roles for autocomplete.
    Supports partial match, prefix ranking, acronyms, and popularity ordering.
    """
    return search_roles(db=db, query=q, limit=limit, offset=offset)


@router.get("/canonical", response_model=List[str])
def list_canonical_roles(
    db: Session = Depends(deps.get_db),
):
    """
    Returns the distinct list of all 107 canonical supported roles.
    """
    return get_all_canonical_roles(db=db)


@router.get("/", response_model=Dict[str, Any])
def get_roles_default(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(deps.get_db),
):
    """
    Returns default top job roles ordered by question availability.
    """
    return search_roles(db=db, query=None, limit=limit, offset=offset)

