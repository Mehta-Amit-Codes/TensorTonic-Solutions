
def validate_records(records: list, schema: list) -> list:
    """
    Validate warehouse records against an ordered schema.
    Returns one result dictionary per record.
    """
    results = []

    type_checks = {
        "int": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "float": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "str": lambda v: isinstance(v, str)
    }

    for record_index, record in enumerate(records):
        errors = []

        for field in schema:
            column = field["column"]

            # 1. Check if column exists
            if column not in record:
                errors.append(f"{column}: missing")
                continue

            value = record[column]

            # 2. Check nullability
            if value is None:
                if not field["nullable"]:
                    errors.append(f"{column}: null")
                continue

            expected_type = field["type"]

            # 3. Check data type
            if not type_checks[expected_type](value):
                errors.append(
                    f"{column}: expected {expected_type}, got {type(value).__name__}"
                )
                continue

            # 4. Check numeric range
            if expected_type in ("int", "float"):
                if (
                    ("min" in field and value < field["min"])
                    or
                    ("max" in field and value > field["max"])
                ):
                    errors.append(f"{column}: out of range")

        results.append({
            "record_index": record_index,
            "is_valid": not errors,
            "errors": errors
        })

    return results
