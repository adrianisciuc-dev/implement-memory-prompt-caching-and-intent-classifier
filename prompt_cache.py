"""
Temă 2 — Prompt Caching cu Anthropic (cache_control: ephemeral)

Demonstrează:
 - Prima cerere: MISS (cache_creation > 0, plătești 1.25× input)
 - Cererile următoare: HIT (cache_read > 0, plătești 0.1× input → −90% cost)

Cerința minimă de tokeni pentru activarea cache-ului:
 - Claude 3.x:   1024 tokeni
 - Sonnet 4.x:   2048 tokeni  ← modelul implicit din llm.py
"""
import time
import os

from dotenv import load_dotenv
from llm import chat

load_dotenv(override=True)

# ── Document fix (~2500 tokeni) — în producție, înlocuiește cu documentul real.
# Repetăm contractul de bază de 3× pentru a depăși pragul de 2048 tokeni.
_BASE_CONTRACT = """
CONTRACT DE PRESTARE SERVICII nr. 2024-001

Încheiat astăzi, 01.01.2024, între:
FURNIZOR: SC TECH SOLUTIONS SRL, CUI RO12345678, Str. Victoriei 10, București,
reprezentată de Ion Popescu, Director General ("Prestator"),
și
BENEFICIAR: SC MEGA RETAIL SA, CUI RO87654321, Bd. Unirii 25, București,
reprezentată de Andrei Ionescu, Director Executiv ("Beneficiar").

Art. 1 — OBIECT: Prestatorul furnizează servicii de consultanță IT și dezvoltare
software conform specificațiilor tehnice din Anexa 1.

Art. 2 — DURATĂ: 12 luni de la 01.01.2024, cu prelungire prin act adițional
semnat cu ≥30 de zile înainte de expirare.

Art. 3 — VALOARE ȘI PLATĂ: 120.000 EUR + TVA, plătibil lunar (10.000 EUR/lună),
scadent în ultima zi lucrătoare, prin transfer în IBAN RO49AAAA1B31007593840000
(Banca Transilvania), în 30 de zile de la factură.

Art. 4 — OBLIGAȚII PRESTATOR:
 a) Furnizează serviciile conform standardelor din Anexa 2;
 b) Respectă termenele din Planul de proiect (Anexa 3);
 c) Asigură personal calificat și rapoarte lunare de progres;
 d) Menține confidențialitatea informațiilor Beneficiarului.

Art. 5 — OBLIGAȚII BENEFICIAR:
 a) Achită contravaloarea în termenele stabilite;
 b) Pune la dispoziție infrastructura și accesele necesare;
 c) Desemnează un manager de proiect și aprobă specificațiile în 5 zile lucrătoare.

Art. 6 — PENALITĂȚI:
 - Întârziere la plată (Beneficiar): 0.1%/zi din suma neachitată;
 - Nerespectare termen livrare (Prestator): 0.05%/zi din valoarea lunii.

Art. 7 — FORȚĂ MAJORĂ: Niciuna din părți nu răspunde pentru neexecutare din cauza
unui eveniment de forță majoră, notificat în 5 zile de la producere.

Art. 8 — CONFIDENȚIALITATE: Ambele părți mențin confidențialitatea informațiilor
comerciale și tehnice timp de 3 ani după încetarea contractului.

Art. 9 — LITIGII: Soluționare amiabilă; în caz de eșec — instanțele din București.

Art. 10 — DISPOZIȚII FINALE: Contractul + Anexele 1-3 reprezintă acordul integral.
Modificările se fac exclusiv prin acte adiționale semnate de ambele părți.

ANEXA 1 — SPECIFICAȚII TEHNICE:
Serviciile acoperă: dezvoltare aplicații web (React, FastAPI), integrări API externe,
configurare infrastructură cloud (AWS/GCP), audit de securitate trimestrial,
suport tehnic 8×5 cu SLA de răspuns de 4 ore pentru P1, 8 ore pentru P2.

ANEXA 2 — STANDARDE DE CALITATE:
- Acoperire teste unitare ≥80%;
- Code review obligatoriu pentru orice PR;
- Deployment în producție exclusiv vineri înainte de 12:00;
- Incident post-mortem în 48h pentru incidente P1.

ANEXA 3 — PLAN DE PROIECT:
Etapa 1 (Ian-Mar): Analiză cerințe și arhitectură — livrable: document de design;
Etapa 2 (Apr-Jun): Dezvoltare MVP — livrable: aplicație funcțională în staging;
Etapa 3 (Jul-Sep): Testare și QA — livrable: raport de acceptanță;
Etapa 4 (Oct-Dec): Lansare producție și suport post-lansare.
"""

FIXED_DOCUMENT = (_BASE_CONTRACT * 3).strip()

# ── System cu cache_control pe blocul static (document + instrucțiuni fixe)
SYSTEM_WITH_CACHE = [
    {
        "type": "text",
        "text": "Ești un analist expert în documente financiare și contracte.",
    },
    {
        "type": "text",
        "text": FIXED_DOCUMENT,
        "cache_control": {"type": "ephemeral"},   # ← prefixul care se cache-uiește
    },
]

# Prețuri Claude Sonnet 4 ($/1M tokeni)
PRICE = {
    "input":    3.00,
    "creation": 3.75,   # 1.25× input — scriere cache
    "read":     0.30,   # 0.10× input — citire cache
    "output":  15.00,
}


def ask_cached(question: str, call_nr: int) -> dict:
    t0 = time.perf_counter()
    answer, usage = chat(question, system=SYSTEM_WITH_CACHE, return_usage=True)
    latency_ms = (time.perf_counter() - t0) * 1000

    created = usage["cache_creation_input_tokens"]
    read    = usage["cache_read_input_tokens"]
    fresh   = usage["input_tokens"]
    out     = usage["output_tokens"]

    cost = (
        created * PRICE["creation"] / 1_000_000
        + read   * PRICE["read"]     / 1_000_000
        + fresh  * PRICE["input"]    / 1_000_000
        + out    * PRICE["output"]   / 1_000_000
    )

    status = "MISS (cache creat)" if created > 0 else "HIT  (cache citit)"
    print(f"\n[Call {call_nr}] {status}")
    print(f"  Latență:         {latency_ms:>7.0f} ms")
    print(f"  cache_creation:  {created:>7} tokeni  (1.25× cost)")
    print(f"  cache_read:      {read:>7} tokeni  (0.10× cost)")
    print(f"  fresh_input:     {fresh:>7} tokeni")
    print(f"  output:          {out:>7} tokeni")
    print(f"  Cost estimat:    ${cost:.6f}")
    print(f"  Răspuns:         {answer[:100].strip()}...")

    return {
        "call": call_nr,
        "status": status,
        "latency_ms": latency_ms,
        "created": created,
        "read": read,
        "cost": cost,
    }


if __name__ == "__main__":
    questions = [
        "Care sunt penalitățile contractuale și în ce situații se aplică?",
        "Cât durează contractul și cum poate fi prelungit?",
        "Care sunt obligațiile principale ale Prestatorului?",
    ]

    results = [ask_cached(q, i + 1) for i, q in enumerate(questions)]

    # ── Sumar comparativ
    base_cost    = results[0]["cost"]
    base_latency = results[0]["latency_ms"]

    print("\n" + "=" * 52)
    print("SUMAR — economii față de Call 1 (MISS baseline)")
    print("=" * 52)
    for r in results[1:]:
        saved_cost    = (1 - r["cost"] / base_cost) * 100        if base_cost    > 0 else 0
        saved_latency = (1 - r["latency_ms"] / base_latency) * 100 if base_latency > 0 else 0
        print(
            f"  Call {r['call']}: cost −{saved_cost:.1f}%"
            f",  latență −{saved_latency:.1f}%"
        )
