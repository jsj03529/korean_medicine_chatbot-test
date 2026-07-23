from __future__ import annotations


EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

BUILD_STATUSES = {"building", "shadow", "active", "retired", "failed"}
UNIT_TYPES = {"curated_answer", "operation_fact", "patient_guidance", "research_claim"}
CLAIM_TYPES = {"summary", "mechanism", "clinical_effect"}
ANSWER_MODES = {"direct", "supportive", "cautious", "not_applicable"}
CONCEPT_ROLES = {"condition", "intervention", "outcome", "symptom", "population", "setting", "topic"}


def validate_embedding_contract(model: str, dimensions: int) -> None:
    if model != EMBEDDING_MODEL or dimensions != EMBEDDING_DIMENSIONS:
        raise ValueError(
            "Hybrid retrieval v1 requires "
            f"{EMBEDDING_MODEL} with {EMBEDDING_DIMENSIONS} dimensions; "
            "changing the embedding contract requires a new migration."
        )
