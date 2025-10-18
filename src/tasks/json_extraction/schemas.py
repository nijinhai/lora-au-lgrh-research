"""JSON Schema definitions for SWDE verticals"""

# University vertical schema
UNIVERSITY_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "phone": {"type": "string"},
        "website": {"type": "string", "format": "uri"},
        "type": {"type": "string"}
    },
    "required": ["name"],
    "additionalProperties": False
}

# Restaurant vertical schema
RESTAURANT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "address": {"type": "string"},
        "phone": {"type": "string"}
    },
    "required": ["name"],
    "additionalProperties": False
}

# Job vertical schema
JOB_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "company": {"type": "string"},
        "location": {"type": "string"},
        "date": {"type": "string"}  # 可后续改为 date-time format
    },
    "required": ["title"],
    "additionalProperties": False
}

# Schema registry
SCHEMAS = {
    "university": UNIVERSITY_SCHEMA,
    "restaurant": RESTAURANT_SCHEMA,
    "job": JOB_SCHEMA
}


def get_schema(vertical: str) -> dict:
    """Get schema for a given vertical"""
    if vertical not in SCHEMAS:
        raise ValueError(f"Unknown vertical: {vertical}. Available: {list(SCHEMAS.keys())}")
    return SCHEMAS[vertical]

