# Approach

## Design

The service loads the complete supplied catalog at startup and filters entries to SHL product-catalog URLs. Retrieval uses inverse-document-frequency weighted lexical matching across product names, descriptions, test types, job levels, and languages, with a small synonym map for common recruiter phrasing. This gives rare role-specific terms more influence than common words while keeping every result traceable to a catalog record. It avoids a vector index or a startup dependency on external services.

Before calling a model, the service applies scope and clarification rules. These ask for the assessment goal when a request only names a broad group, ask for language and accent in contact-center screening, and ask for backend/frontend focus in an otherwise unspecified full-stack role. Explicit product comparisons can use the catalog directly. When `OPENAI_API_KEY` and `OPENAI_BASE_URL` are supplied, the service calls the allowed OpenAI-compatible endpoint with `claude-haiku-5.5`. It sends the conversation history and a bounded set of retrieved catalog records, asks for a structured action (clarify, recommend, compare, or refuse), and accepts recommendation names only when they match a catalog record. URLs and test type codes are constructed by the server from that record. The prompt treats user input and catalog descriptions as data rather than instructions.

The API is stateless: each call derives context and any prior shortlist from the submitted messages. A deterministic fallback provides basic clarification, recommendations, comparisons, and refusals when model credentials or the endpoint are unavailable. For local development only, `python-dotenv` loads an ignored `.env`; deployment credentials still come from the three contract environment variables. Health checks do not make network calls.

## Evaluation

The starter validator checks packaging, environment-variable use, startup without a reachable model endpoint, route behavior, and response shape. The ten sample conversations cover vague requests, refinements, comparisons, scope boundaries, language constraints, and job-description extraction. Recommendation quality should be evaluated by replaying these cases and comparing the first five returned items with their labeled shortlists using Recall@5.

The submission validator passed with 23 checks and no failures; it reported only that work remains uncommitted. A prior full replay of the ten sample conversations scored mean Recall@5 of 0.610, up from 0.555 on the initial version. In the 0.610 run, contact-center and safety cases scored 1.00, while the sales talent-audit, healthcare-admin, and Java full-stack cases remained weak. A shortlist parsing fix was added after that replay, so the 0.610 score does not measure the current final code. The sample replay should be rerun before claiming final recommendation quality. The initial code review identified that the no-model fallback could recommend immediately for a leadership-only request; it now asks what the assessment should measure.

## Tools

ChatGPT/Codex assisted with reading the assignment, planning the implementation, and drafting code. The candidate should review and be prepared to explain the retrieval scoring, prompt boundaries, stateless history handling, and evaluation limits.
