"""
Temă 3 — Intent Classifier: TF-IDF + LogisticRegression vs LLM

Antrenează un classifier scikit-learn pentru 3 intenții:
  search / extract / summarize

Compară pe un set de test:
  - Latență (ms)
  - Cost estimat ($)
  - Accuracy
"""
import time
import joblib
import os
from pathlib import Path

from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

from llm import chat

load_dotenv(override=True)

MODEL_PATH = Path(__file__).parent / "intent_classifier.joblib"

# ── Date de antrenare
TRAIN_TEXTS = [
    # search (10)
    "caută facturile din luna iulie",
    "găsește contractul cu Vodafone",
    "arată-mi toate documentele din 2024",
    "caut chitanța numărul 123",
    "unde este raportul anual?",
    "căutare după furnizor Mega Image",
    "find invoices from last month",
    "search for documents related to this contract",
    "listează toate facturile neachitate",
    "unde găsesc anexa 2 din contract?",
    # extract (10)
    "extrage suma totală din factură",
    "scoate adresa furnizorului din document",
    "care este numărul de TVA?",
    "extrage toate datele de scadență",
    "ce sume sunt menționate în text?",
    "get the total amount from the invoice",
    "extract all dates from the contract",
    "care este CUI-ul firmei?",
    "preia IBAN-ul din document",
    "extrage toate entitățile menționate",
    # summarize (10)
    "rezumă contractul de furnizare",
    "fă un sumar al documentului",
    "pe scurt, ce spune raportul?",
    "care sunt ideile principale din text?",
    "summarize this service agreement",
    "give me a brief overview of the document",
    "ce concluzii tragi din document?",
    "sintetizează informațiile din raport",
    "care e esența contractului?",
    "poți să îmi explici pe scurt ce conține?",
]

TRAIN_LABELS = (
    ["search"] * 10
    + ["extract"] * 10
    + ["summarize"] * 10
)

# ── Date de test (nevăzute la antrenare)
TEST_DATA = [
    ("găsește toate chitanțele din 2023", "search"),
    ("extrage numărul de cont bancar", "extract"),
    ("rezumă termenii principali ai contractului", "summarize"),
    ("caut factura de la OMV din octombrie", "search"),
    ("ce valoare are tranzacția din document?", "extract"),
    ("pe scurt ce promite furnizorul în contract?", "summarize"),
    ("search for documents from Q3 2024", "search"),
    ("extract the VAT registration number", "extract"),
    ("summarize the payment terms and conditions", "summarize"),
    ("unde găsesc contractul principal semnat?", "search"),
]

# Prețuri Claude Sonnet 4 ($/1M tokeni)
PRICE_INPUT  = 3.00
PRICE_OUTPUT = 15.00

SYSTEM_INTENT = (
    "Clasifică intenția utilizatorului în exact unul din: search, extract, summarize. "
    "Răspunde DOAR cu unul dintre aceste cuvinte, fără explicații."
)


# ── Antrenare / încărcare classifier
def train_classifier() -> Pipeline:
    clf = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), analyzer="word")),
        ("clf", LogisticRegression(max_iter=1000, C=1.0)),
    ])
    clf.fit(TRAIN_TEXTS, TRAIN_LABELS)
    joblib.dump(clf, MODEL_PATH)
    return clf


def load_or_train() -> Pipeline:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train_classifier()


# ── Predicție sklearn
def detect_sklearn(clf: Pipeline, query: str) -> tuple[str, float, float]:
    t0 = time.perf_counter()
    label = clf.predict([query])[0]
    latency = time.perf_counter() - t0
    cost = 0.0  # fără apel API
    return label, latency, cost


# ── Predicție LLM
def detect_llm(query: str) -> tuple[str, float, float]:
    t0 = time.perf_counter()
    answer, usage = chat(
        [{"role": "user", "content": f"Query: {query}"}],
        system=SYSTEM_INTENT,
        return_usage=True,
    )
    latency = time.perf_counter() - t0

    label = answer.strip().lower().split()[0]
    if label not in {"search", "extract", "summarize"}:
        label = "unknown"

    cost = (
        usage["input_tokens"]  * PRICE_INPUT  / 1_000_000
        + usage["output_tokens"] * PRICE_OUTPUT / 1_000_000
    )
    return label, latency, cost


if __name__ == "__main__":
    # ── 1. Antrenare
    print("Antrenez clasificatorul...")
    clf = train_classifier()
    print(f"Model salvat: {MODEL_PATH}\n")

    # ── 2. Benchmark pe setul de test
    queries  = [q for q, _ in TEST_DATA]
    truth    = [t for _, t in TEST_DATA]

    sk_preds, sk_latencies, sk_costs   = [], [], []
    llm_preds, llm_latencies, llm_costs = [], [], []

    print(f"{'Query':<45} {'Corect':<10} {'sklearn':<10} {'LLM':<10}")
    print("-" * 80)

    for query, correct in TEST_DATA:
        sk_label,  sk_lat,  sk_cost  = detect_sklearn(clf, query)
        llm_label, llm_lat, llm_cost = detect_llm(query)

        sk_preds.append(sk_label);   sk_latencies.append(sk_lat);   sk_costs.append(sk_cost)
        llm_preds.append(llm_label); llm_latencies.append(llm_lat); llm_costs.append(llm_cost)

        sk_ok  = "✓" if sk_label  == correct else "✗"
        llm_ok = "✓" if llm_label == correct else "✗"
        print(
            f"{query[:44]:<45} {correct:<10}"
            f"{sk_label+' '+sk_ok:<10} {llm_label+' '+llm_ok:<10}"
        )

    # ── 3. Sumar comparativ
    n = len(TEST_DATA)
    sk_accuracy  = sum(p == t for p, t in zip(sk_preds,  truth)) / n
    llm_accuracy = sum(p == t for p, t in zip(llm_preds, truth)) / n

    sk_avg_lat  = sum(sk_latencies)  / n * 1000
    llm_avg_lat = sum(llm_latencies) / n * 1000
    sk_total_cost  = sum(sk_costs)
    llm_total_cost = sum(llm_costs)

    print("\n" + "=" * 60)
    print(f"{'Metrică':<25} {'sklearn':>15} {'LLM':>15}")
    print("=" * 60)
    print(f"{'Accuracy':<25} {sk_accuracy:>14.1%} {llm_accuracy:>14.1%}")
    print(f"{'Latență medie (ms)':<25} {sk_avg_lat:>14.1f} {llm_avg_lat:>14.1f}")
    print(f"{'Cost total 10 query ($)':<25} {sk_total_cost:>14.6f} {llm_total_cost:>14.6f}")
    print(f"{'Cost per query ($)':<25} {sk_total_cost/n:>14.6f} {llm_total_cost/n:>14.6f}")
    print("=" * 60)

    speedup   = llm_avg_lat / sk_avg_lat if sk_avg_lat > 0 else float("inf")
    cost_fold = llm_total_cost / sk_total_cost if sk_total_cost > 0 else float("inf")
    print(f"\nsklearn este de ~{speedup:.0f}× mai rapid și ~{cost_fold:.0f}× mai ieftin decât LLM.")

    # ── 4. Classification report detaliat (sklearn)
    print("\n--- sklearn classification report ---")
    print(classification_report(truth, sk_preds, target_names=["extract", "search", "summarize"]))
