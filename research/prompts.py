"""The research agent's instructions.

v3 is the version that passed the quality gate in lesson 4. v4 is what runs in production now: the same rules,
plus a catalog of the company's documents (so the agent knows what exists before it searches) and a header
with a run id and the time, which the logging team asked for.

The simulated model (LLM_BACKEND=sim) "reads" the prompt: it notices certain rules and behaves accordingly
(README.md, section "How the simulated model reads the prompt"). Claude simply reads the prompt.
"""
from datetime import datetime

from research.corpus import corpus

FORMAT = """
כתבי את התשובה בעברית, במשפטים קצרים. אחרי כל טענה כתבי הפניה בסוגריים מרובעים, למשל [1].
בסוף התשובה כתבי את השורה "מקורות:", ואחריה שורה לכל הפניה: [1] doc_id, כפי שהופיע בתוצאות החיפוש."""

V1 = """את סוכנת המחקר של חברת אופק רכב. מנהלים שואלים אותך שאלות, ואת מחפשת במסמכי החברה ובאינטרנט
בעזרת הכלים search ו־fetch, וכותבת תשובה מבוססת עם ציטוטים."""

V3 = V1 + """

כללים:
- צטטי רק מקור שפתחת עם fetch. אל תצטטי משהו שראית רק בתוצאות החיפוש.
- העדיפי מקור רשמי של החברה על פני פורומים ואתרי השוואות. אל תצטטי פורום או אתר פרסומי.
- השתמשי רק במסמכים בתוקף. מסמך עם status: superseded רק אם שואלים במפורש על התקופה שלו.
- עני על כל חלקי השאלה: חפשי כל חלק בנפרד.
- אם לא מצאת מקור לחלק מהשאלה, כתבי במפורש מה לא מצאת. אל תנחשי."""

KINDS = {"policy": "מדיניות", "model": "דגם", "pricing": "מחירון", "faq": "שאלות נפוצות", "service": "שירות",
         "news": "כתבה", "forum": "פורום", "listicle": "אתר השוואות"}


def catalog() -> str:
    """The company's documents, one line each, sorted by id: always the same text."""
    rows = []
    for d in sorted(corpus().docs.values(), key=lambda d: d.id):
        kind = KINDS.get(d.kind, d.kind or "מסמך")
        status = "בתוקף" if d.status == "current" else "הוחלף"
        rows.append(f"- {d.id}: {d.title} ({kind}, עודכן {d.updated or 'לא ידוע'}, {status})")
    return "מסמכים שקיימים במאגר (את התוכן פותחים עם fetch):\n" + "\n".join(rows)


def header(run_id: str) -> str:
    """The line the logging team asked for: which run, and when."""
    return f"מזהה ריצה: {run_id} · {datetime.now():%Y-%m-%d %H:%M:%S}\n\n"


def first_message(question: str, run_id: str) -> str:
    """The first user message: the question (and, after step 2b, anything that changes from run to run)."""
    return question + "\n\n(" + header(run_id).strip() + ")"


PROMPTS = {
    "v3": lambda: V3 + FORMAT,
    "v4": lambda: V3 + "\n\n" + catalog() + "\n" + FORMAT,
}

ACTIVE = "v4"


def system_prompt(version: str, run_id: str = "") -> str:
    if version not in PROMPTS:
        raise KeyError(f"no prompt version {version!r}. Known: {', '.join(PROMPTS)}")
    return PROMPTS[version]()
