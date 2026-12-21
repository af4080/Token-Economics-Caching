"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(question, answer): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use the question text and the cheap model's answer report, never the expected answer:
in production there is none.
"""
import re

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    Start by running the all-Haiku configuration (python bench.py --config haiku) and reading, per category,
    where Haiku fails. Then write rules that send those questions to Sonnet. Look at the questions themselves
    (evals/tasks.jsonl): what do the hard ones have in common?"""
    text = question.strip()

    # Prices and explicit currentness markers can require the newest source; the small model is more likely to
    # use an older or superseded document for these questions.
    if re.search(r"(?:מחיר|היום|כרגע|נוכחי|עדכני|אחרון|דמי ההובלה|ההכנה|20\d{2})", text):
        return SONNET

    # Multiple requested answers require the small model to keep every part, which it may omit.
    if len(split_parts(text)) > 1:
        return SONNET

    # Comparison language requires matching facts across two or more subjects.
    if re.search(r"(?:בין|לעומת|הבדל|שונה|השווא)", text):
        return SONNET

    # A request for several named facts, or a list ("אילו"), needs stronger synthesis.
    if re.search(r"(?:הספק.{0,30}צריכת|אילו)", text):
        return SONNET

    # Very long questions usually contain extra constraints or several requests that are easy to miss.
    if len(text) > 90:
        return SONNET

    return HAIKU


def needs_escalation(question: str, answer: str) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    text = answer.strip()
    if not text or len(text) < 20:
        return True, "answer is empty or too short"

    # A gap answer is an intentional no-source response, so it does not need a citation.
    is_gap = GAP in text

    # The task format requires claims to cite a source and the source list to define that citation.
    answer_body, _, source_tail = text.partition("מקורות:")
    claim_lines = [line for line in answer_body.splitlines() if re.search(r"\[\d+\]", line)]
    source_refs = re.findall(r"^\s*\[(\d+)\]\s*([\w\-./:]+)", source_tail, re.M)
    source_numbers = {int(n) for n, _ in source_refs}
    cited_numbers = {int(n) for line in claim_lines for n in re.findall(r"\[(\d+)\]", line)}
    if not is_gap and (not source_refs or not cited_numbers or not cited_numbers <= source_numbers):
        return True, "answer has missing or unresolved citations"

    # A number-bearing question must produce a number; a gap answer is exempt.
    number_question = re.search(r"(?:מחיר|עולה|עלות|כמה|לכמה|כמות|מספר|קיבולת|טווח|הספק|דמי|שנים)", question)
    answer_numbers = re.sub(r"\[\d+\]", "", answer_body)
    if number_question and not is_gap and not re.search(r"\d", answer_numbers):
        return True, "number-bearing question has no number"

    # The small model can omit one of several requested answers.
    answer_parts = len(claim_lines)
    question_parts = len(split_parts(question))
    if question_parts > 1 and answer_parts < question_parts:
        return True, "answer has fewer parts than the question"

    # Explicit uncertainty is a sign that the first answer is not reliable.
    if re.search(r"(?:לא יודע|לא ידוע|אין לי מידע|לא בטוח|לא ניתן לקבוע|לא ניתן לדעת)", text):
        return True, "answer is hedged"

    # A superseded price source is a direct signal for a current-price question; historical comparisons and
    # unrelated warranty/source references are intentionally excluded to avoid escalating them.
    if re.search(r"(?:מחיר|עולה|עלות)", question):
        for _, ref in source_refs:
            doc = corpus().docs.get(ref) or next((d for d in corpus().docs.values() if d.url == ref), None)
            if doc and doc.status == "superseded":
                return True, "answer cites a superseded source"

    return False, ""
