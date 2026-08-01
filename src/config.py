"""
config.py
Central place for tunable parameters that control retrieval reliability.

CONFIDENCE_THRESHOLD is the key knob: it decides how strict the app is about
saying "I don't know" instead of guessing from weakly-related context.
Raise it -> fewer wrong/hallucinated answers, more honest refusals.
Lower it -> more permissive, but higher risk of answering off-topic questions.

This is compared directly against the baseline embedding cosine similarity
score of the top retrieved chunk (a plain 0-1 value). With the
all-MiniLM-L6-v2 model on paragraph-length chunks, genuinely relevant matches
commonly score in the 0.15-0.45 range and clearly unrelated topics (e.g. a
question about photosynthesis against docs about Python/ML/distributed
systems) typically score well under 0.15. Tune this value against your own
corpus using debug mode if it feels too strict or too loose.
"""
CONFIDENCE_THRESHOLD = 0.20

# How many candidates baseline retrieval pulls before reranking narrows them down.
DEFAULT_CANDIDATE_POOL = 20

# How many top results to keep after reranking.
DEFAULT_TOP_K = 5
