"""Check native Nemotron Decision registration and the HTTP contract in the pinned image."""

from transformers.decision import Question, label_token_ids
from vllm.entrypoints.generate.structured_decisions.api_router import router
from vllm.entrypoints.generate.structured_decisions.protocol import (
    StructuredDecisionRequest,
)
from vllm.model_executor.models import ModelRegistry

assert Question and label_token_ids
assert "NemotronForDecision" in ModelRegistry.get_supported_archs()
assert any(route.path == "/v1/systemone" for route in router.routes)
request = StructuredDecisionRequest(
    state={"ticket": "A customer requests a copy of their invoice."},
    questions={"urgent": {"type": "noul", "instructions": "Is it urgent?"}},
    read_kwargs={"decision_attention_layout": "state_sees_no_questions"},
)
assert request.read_kwargs == {"decision_attention_layout": "state_sees_no_questions"}
