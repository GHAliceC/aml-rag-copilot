#!/usr/bin/env python3
"""
Deterministic generator for the synthetic AML dataset: CASE-11 .. CASE-50 (40 generated cases).

    python scripts/generate_synthetic_data.py

The final dataset has exactly 50 cases:
    CASE-01 .. CASE-10   hand-written seed cases (their documents and golden labels are never modified; the labels
                         are read from, and written back to, eval/golden_cases.json)
    CASE-11 .. CASE-50   generated here from the scenario patterns listed below with a fixed random seed

Class balance of the final 50 cases:   15 legitimate  /  20 suspicious  /  15 insufficient-or-conflicting evidence.

Files written (re-running reproduces byte-identical output and removes stale files from earlier runs):
    data/transactions/CASE-NN_TXN-*.json      one TransactionAlert per generated case
    data/compliance_docs/*.md                 KYC profile, company structure / beneficial ownership, company
                                              registration extract, contract, invoice and other supporting documents
    eval/golden_cases.json                    ground truth for ALL 50 cases (GoldenCaseSet)
    data/cases.md                             human-readable table of all 50 cases
    data/generated_docs_manifest.txt          names of the generated documents (used to clean up stale files)

How a case is built
    * Each scenario pattern is a function `a_<pattern>()` below. It creates fictional entities (a customer, a counterparty
      and usually a "twin"), writes the documents that exist in that scenario, builds the alert, and calls `emit()`
      with the expected labels (risk level, evidence status, human review, red flags, expected/forbidden files).
    * Every case contains at least one DISTRACTOR document: a document about a different entity that shares a distinctive
      name word (or an amount) with the real one. A retriever or LLM that is not careful will cite it; the golden
      case lists it under `forbidden_files`.
    * Documents that are context rather than decisive proof (for example the customer's company structure) are not
      listed in `expected_reference_files` but are in the corpus, so retrieval must find the right ones among ~300 files.

Everything is fictional. Names are random syllable combinations; accounts use obvious test formats (ACCT-xxxxxx).
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DOCS_DIR = ROOT / "data" / "compliance_docs"
TXN_DIR = ROOT / "data" / "transactions"
EVAL_DIR = ROOT / "eval"

R = random.Random(20261203)
FIRST_CASE = 11
FOOT = "\n_Synthetic document for prototype testing. All entities are fictional._\n"

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def money(x) -> str:
    """Format an amount with thousands separators and two decimals."""
    return f"{x:,.2f}"


def n0(x) -> str:
    """Format a number with thousands separators and no decimals."""
    return f"{x:,.0f}"


def slugify(s: str) -> str:
    """Lower-case, file-name-safe slug."""
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def add_months(d: date, m: int) -> date:
    """Add months to a date (the day is clamped to 28 so the result is always valid)."""
    y, mo = d.year + (d.month - 1 + m) // 12, (d.month - 1 + m) % 12 + 1
    return date(y, mo, min(d.day, 28))


def rand_date(lo=date(2026, 10, 12), hi=date(2026, 11, 30)) -> date:
    """Random alert date inside the dataset window (mid-October to end of November 2026)."""
    return lo + timedelta(days=R.randint(0, (hi - lo).days))


def stamp(d: date, hh: int | None = None, mm: int | None = None) -> str:
    """ISO-8601 UTC timestamp for a date; hour and minute are random unless given."""
    return f"{d.isoformat()}T{R.randint(7, 17) if hh is None else hh:02d}:{R.randint(0, 59) if mm is None else mm:02d}:00Z"


def table(headers: list[str], rows: list[list]) -> str:
    """Render a Markdown table."""
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def bullets(items: list[str]) -> str:
    """Render a Markdown bullet list."""
    return "\n".join(f"- {i}" for i in items)


# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #
COUNTRY = dict(US="United States", GB="United Kingdom", CA="Canada", DE="Germany", NL="Netherlands", FR="France",
               IT="Italy", ES="Spain", SE="Sweden", SG="Singapore", JP="Japan", KR="South Korea", MX="Mexico",
               AU="Australia", AE="United Arab Emirates", HK="Hong Kong", SC="Seychelles",
               VG="British Virgin Islands", KY="Cayman Islands", MT="Malta", CY="Cyprus", MH="Marshall Islands",
               IE="Ireland")
LEGAL = dict(US=["Inc.", "LLC", "Corp."], GB=["Ltd"], CA=["Corp."], DE=["GmbH"], NL=["BV"], FR=["SAS"], IT=["S.r.l."],
             ES=["S.L."], SE=["AB"], SG=["Pte Ltd"], JP=["K.K."], KR=["Co., Ltd."], MX=["S.A. de C.V."],
             AU=["Pty Ltd"], AE=["FZE", "FZCO"], HK=["Limited"], SC=["Ltd"], VG=["Ltd"], KY=["Ltd"], MT=["Ltd"],
             CY=["Ltd"], MH=["Corp."], IE=["Ltd"])
CITY = dict(US="Wilmington, Delaware", GB="Manchester", CA="Toronto", DE="Frankfurt", NL="Rotterdam", FR="Lyon",
            IT="Milan", ES="Valencia", SE="Gothenburg", SG="Singapore", JP="Osaka", KR="Busan", MX="Monterrey",
            AU="Melbourne", AE="Dubai", HK="Hong Kong", SC="Victoria, Mahe", VG="Road Town, Tortola",
            KY="George Town, Grand Cayman", MT="Valletta", CY="Limassol", MH="Majuro", IE="Dublin")
_CCY = dict(DE="EUR", NL="EUR", FR="EUR", IT="EUR", ES="EUR", SE="EUR", IE="EUR", MT="EUR", CY="EUR", GB="GBP", CA="CAD")
LEGIT_EXT = ["DE", "NL", "FR", "IT", "ES", "SE", "SG", "JP", "KR", "MX", "AU", "GB", "CA"]
OFFSHORE = ["AE", "HK", "SC", "VG", "KY", "MT"]

INDUSTRIES = {
    "packaging": dict(noun="Packaging", sup="Paper Mills", goods="kraft liner board", unit="metric ton", price=(780, 1150), qty=(40, 160),
                      desc="manufactures corrugated and specialty packaging for food and consumer-goods producers"),
    "coffee": dict(noun="Roasters", sup="Coffee Exporters", goods="green coffee beans", unit="metric ton", price=(3800, 5600), qty=(8, 30),
                   desc="imports and roasts specialty coffee for cafes and grocery chains"),
    "textiles": dict(noun="Apparel", sup="Textile Mills", goods="cotton fabric", unit="roll", price=(420, 780), qty=(100, 400),
                     desc="produces cotton garments for retail brands"),
    "hvac": dict(noun="Climate Systems", sup="Compressor Works", goods="scroll compressors", unit="unit", price=(1900, 3200), qty=(20, 90),
                 desc="installs commercial heating and cooling systems"),
    "electronics": dict(noun="Electronics", sup="Cell Technologies", goods="lithium battery packs", unit="pallet", price=(2400, 4200), qty=(15, 60),
                        desc="distributes consumer-electronics accessories to retailers"),
    "furniture": dict(noun="Furniture", sup="Timber Group", goods="kiln-dried oak timber", unit="cubic meter", price=(900, 1500), qty=(60, 220),
                      desc="manufactures hardwood furniture for hotels and offices"),
    "food": dict(noun="Organics", sup="Grain Growers", goods="organic rolled oats", unit="metric ton", price=(850, 1300), qty=(30, 120),
                 desc="distributes organic dry goods to supermarkets"),
    "solar": dict(noun="Solar", sup="Photovoltaics", goods="photovoltaic panels", unit="pallet", price=(6500, 9800), qty=(8, 40),
                  desc="installs rooftop solar systems for commercial clients"),
    "autoparts": dict(noun="Auto Parts", sup="Brake Systems", goods="brake disc sets", unit="pallet", price=(1800, 3000), qty=(15, 70),
                      desc="wholesales aftermarket brake components to repair shops"),
    "medical": dict(noun="Medical Supply", sup="Healthcare Products", goods="nitrile gloves", unit="pallet", price=(1100, 1900), qty=(30, 120),
                    desc="supplies disposable medical consumables to clinics"),
    "printing": dict(noun="Print Works", sup="Paper Group", goods="coated paper stock", unit="metric ton", price=(1200, 1800), qty=(15, 70),
                     desc="operates a commercial printing and signage business"),
    "chemicals": dict(noun="Cleaning Products", sup="Chemical Industries", goods="surfactant concentrate", unit="metric ton", price=(1600, 2600), qty=(10, 50),
                      desc="blends industrial cleaning products for facility managers"),
}
SERVICES = ["managed IT services", "engineering consulting", "freight brokerage services", "marketing and design services",
            "payroll and HR outsourcing", "quality-assurance testing services", "facility maintenance services"]
SMALL_BIZ = [("Hair Studio", "operates a single-location hair salon"), ("Bakery", "runs a neighbourhood bakery"),
             ("Yoga Studio", "operates a yoga and wellness studio"), ("Cleaning Services", "runs a two-van residential cleaning service"),
             ("Books", "operates a small independent bookstore"), ("Dental Lab", "runs a small family-owned dental laboratory")]
CASH_BIZ = ["coffee", "autoparts", "printing", "furniture", "food"]

_PRE = "Alder Bren Cal Dor Elm Fen Gar Hol Ivy Jor Kel Lun Mar Nor Ost Pel Quin Ren Sal Tor Ulm Vel Wen Yor Zan".split()
_SUF = "dale mont wick ford haven stead field brook crest moor".split()
_FIRST = ("Aiden Beatrix Caleb Dalia Elias Freya Gideon Hana Isaac Janelle Kofi Lena Mateo Nadia Owen Priya Quentin Rosa Samir "
          "Tessa Umar Vera Willem Ximena Yusuf Zoe Anders Bianca Carlos Dmitri Esme Farid Greta Hugo Ingrid Jamal Katya Leon Mira").split()
_LAST = ("Abbott Banerjee Castellano Donnelly Eriksen Fontaine Gallagher Haddad Ibarra Jansen Kowalski Lindqvist Moreau Nakamura "
         "Okonkwo Petrov Quintero Rasmussen Santoro Takahashi Underwood Vasquez Whitlock Yamada Zielinski Armitage Bellamy "
         "Crowley Delacroix Easton Fairbanks Grayson Holloway Iverson Jorgensen Kingsley Lambert Montague Nightingale").split()
_used_words: set[str] = set()
_used_people: set[str] = set()
_used_accts: set[str] = set()
_counters = dict(cust=4000, txn=100, rel=300, inv=0)


def ccy_of(cc: str) -> str:
    """Currency used for a country: EUR for euro countries, GBP / CAD for GB / CA, otherwise USD."""
    return _CCY.get(cc, "USD")


def fresh_word() -> str:
    """A new, never-used fictional name word such as 'Brenwick'."""
    while True:
        w = (R.choice(_PRE) + R.choice(_SUF)).capitalize()
        if w not in _used_words:
            _used_words.add(w)
            return w


def person() -> str:
    """A new, never-used fictional person name."""
    while True:
        n = f"{R.choice(_FIRST)} {R.choice(_LAST)}"
        if n not in _used_people:
            _used_people.add(n)
            return n


# --------------------------------------------------------------------------- #
# Entities
# --------------------------------------------------------------------------- #
@dataclass
class Ent:
    """A fictional company or individual carrying every attribute the document builders need."""
    name: str
    word: str
    noun: str
    slug: str
    cc: str
    legal: str
    reg_no: str
    inc: date
    desc: str = ""
    cust_id: str = ""
    acct: str = ""
    owners: list = field(default_factory=list)   # [(person name, pct)]
    board: list = field(default_factory=list)
    ceo: str = ""
    revenue: int = 0
    employees: int = 0
    individual: bool = False

    @property
    def country(self) -> str:
        """Country name as written in documents."""
        return COUNTRY[self.cc]

    @property
    def ccy(self) -> str:
        """Default currency of the entity's country."""
        return ccy_of(self.cc)

    @property
    def city(self) -> str:
        """Registered-office city."""
        return CITY[self.cc]

    def party(self) -> dict:
        """The entity as the `Party` object of a TransactionAlert."""
        return dict(account_id=self.acct, name=self.name, entity_type="individual" if self.individual else "corporate",
                    country=self.cc, customer_id=self.cust_id or None)


def _owners() -> list:
    """Random ownership: one owner (100%), two (60/40 or 70/30) or three (50/30/20)."""
    k = R.choice([1, 2, 2, 3])
    if k == 1:
        pcts = [100]
    elif k == 2:
        p = R.choice([60, 70]); pcts = [p, 100 - p]
    else:
        pcts = [50, 30, 20]
    return [(person(), p) for p in pcts]


def _mk(word, noun, cc, *, customer, desc="", revenue=0, employees=0, inc=None) -> Ent:
    """Common constructor behind customers, counterparties and twins: name, ids, owners and board."""
    legal = R.choice(LEGAL[cc])
    name = f"{word} {noun} {legal}"
    owners = _owners()
    if customer:
        _counters["cust"] += 1
        cust_id, acct = f"CUST-{_counters['cust']}", f"ACCT-{_counters['cust'] * 100 + 1}"
    else:
        cust_id = ""
        while True:
            acct = f"ACCT-EXT-{cc}-{R.randint(1000, 9999)}"
            if acct not in _used_accts:
                break
    _used_accts.add(acct)
    return Ent(name=name, word=word, noun=noun, slug=slugify(f"{word} {noun}"), cc=cc, legal=legal,
               reg_no=f"{cc}-{R.randint(1000000, 9999999)}", inc=inc or date(R.randint(2005, 2019), R.randint(1, 12), R.randint(1, 28)),
               desc=desc, cust_id=cust_id, acct=acct, owners=owners, board=[owners[0][0], person()], ceo=owners[0][0],
               revenue=revenue, employees=employees)


def make_customer(ik=None, cc=None, noun=None, desc=None, revenue=None, employees=None) -> Ent:
    """A bank customer (has CUST- and ACCT- ids and a KYC profile)."""
    ind = INDUSTRIES.get(ik, {})
    return _mk(fresh_word(), noun or ind["noun"], cc or R.choice(["US", "US", "US", "GB", "CA"]), customer=True,
               desc=desc or ind["desc"], revenue=revenue or R.randint(4, 70) * 1_000_000,
               employees=employees or R.randint(25, 400), inc=date(R.randint(2008, 2021), R.randint(1, 12), R.randint(1, 28)))


def make_external(ik, cc, noun=None, inc=None) -> Ent:
    """An external counterparty (ACCT-EXT-<country>-<n> account, no customer id)."""
    return _mk(fresh_word(), noun or INDUSTRIES[ik]["sup"], cc, customer=False, inc=inc)


def make_twin(e: Ent, noun: str, cc=None, customer=False, desc="", revenue=0) -> Ent:
    """Distractor entity: same distinctive first word, different business (and often a different country)."""
    t = _mk(e.word, noun, cc or e.cc, customer=customer, desc=desc, revenue=revenue, employees=R.randint(30, 300))
    assert t.name != e.name and t.slug != e.slug
    return t


def make_individual() -> Ent:
    """A private individual who is a bank customer."""
    _counters["cust"] += 1
    n = person()
    return Ent(name=n, word=n.split()[0], noun="", slug=slugify(n), cc="US", legal="", reg_no="", inc=date(1970, 1, 1),
               cust_id=f"CUST-{_counters['cust']}", acct=f"ACCT-{_counters['cust'] * 100 + 1}", individual=True, ceo=n)


# --------------------------------------------------------------------------- #
# Document builders
# --------------------------------------------------------------------------- #
# File name of the entity's KYC profile.
def fn_kyc(e): return f"kyc_{e.slug}.md"
# File name of the entity's company structure / beneficial ownership document.
def fn_struct(e): return f"company_structure_{e.slug}.md"
# File name of the entity's company registration extract.
def fn_reg(e): return f"company_registration_{e.slug}.md"


def kyc_doc(e: Ent, activity: list[str], *, risk="Low", review="2026-03-12", desc=None, extra="", owners=None) -> str:
    """KYC profile of a company customer: business, declared owners, expected activity, screening."""
    own = owners if owners is not None else e.owners
    rev = f"USD {e.revenue / 1_000_000:.1f} million" if e.revenue >= 1_000_000 else f"USD {n0(e.revenue)}"
    return f"""# KYC Profile: {e.name}

- Customer ID: {e.cust_id}
- Account: {e.acct}
- Last review date: {review}
- Next review due: {add_months(date.fromisoformat(review), 24).isoformat()}
- Overall risk rating: {risk}

## 1. Business Description
{e.name} {desc or e.desc}. Declared annual revenue is approximately {rev}. The company has {e.employees} employees and is registered in {e.country}.

## 2. Declared Beneficial Owners
{table(["Name", "Ownership"], [[n, f"{p}%"] for n, p in own])}

## 3. Authorised Persons
Legal representative and CEO: {e.ceo}. Account instructions are accepted only from authorised signatories on the mandate.

## 4. Expected Account Activity
{bullets(activity)}

## 5. Screening Results
No sanctions or PEP matches for the company or its declared beneficial owners at the review date. No adverse media.
{extra}{FOOT}"""


def kyc_person_doc(p: Ent, wealth: list[str], activity: list[str], review="2026-04-20") -> str:
    """KYC profile of an individual customer: background, source of funds, expected activity."""
    return f"""# KYC Profile: {p.name} (Individual)

- Customer ID: {p.cust_id}
- Account: {p.acct}
- Last review date: {review}
- Overall risk rating: Low

## 1. Customer Background
{p.name} is a private individual resident in the United States.

## 2. Source of Funds and Wealth
{bullets(wealth)}

## 3. Expected Account Activity
{bullets(activity)}

## 4. Screening Results
No sanctions or PEP matches. No adverse media.
{FOOT}"""


def structure_doc(e: Ent, *, shareholders=None, ubo_lines=None, group=None, notes=None, as_of="2026-06-30") -> str:
    """Ownership and control document: shareholders, ultimate beneficial owners (>= 25%), directors, group structure."""
    sh = shareholders or [[n, "Individual", e.country, f"{p}%"] for n, p in e.owners]
    ubo = ubo_lines or [f"{n}: {p}% (direct)" for n, p in e.owners if p >= 25] or ["No individual holds 25% or more."]
    return f"""# Corporate Structure and Beneficial Ownership: {e.name}

- Registration number: {e.reg_no}
- Structure as of: {as_of}
- Source: customer declaration and registry filings

## 1. Shareholders
{table(["Shareholder", "Type", "Jurisdiction", "Holding"], sh)}

## 2. Ultimate Beneficial Owners (25% or more)
{bullets(ubo)}

## 3. Directors and Authorised Signatories
{table(["Name", "Role", "Appointed"], [[e.board[0], "Director and CEO", e.inc.isoformat()], [e.board[1], "Director", add_months(e.inc, 30).isoformat()]])}

## 4. Group Structure
{group or "The company is a stand-alone entity with no parent company and no subsidiaries."}

## 5. Notes
{bullets(notes or ["No nominee arrangements or bearer shares are recorded."])}
{FOOT}"""


def registration_doc(e: Ent, *, status="Active", changes=None, activity=None, capital=None, notes=None, as_of="2026-11-02",
                     address=None, officers=None) -> str:
    """Company registry extract: registration number, status, officers, change history, notes."""
    chg = changes or [(e.inc.isoformat(), "Company incorporated")]
    off = officers or [[e.board[0], "Director and CEO", e.inc.isoformat()], [e.board[1], "Director", add_months(e.inc, 30).isoformat()]]
    return f"""# Company Registration Extract: {e.name}

- Registry: Companies Registry of {e.country}
- Registration number: {e.reg_no}
- Extract date: {as_of}
- Legal form: {e.legal}
- Status: {status}

## 1. Registered Details
- Date of incorporation: {e.inc.isoformat()}
- Registered office: {address or e.city + ", " + e.country}
- Registered activity: {activity or e.desc or "General trading"}
- Issued share capital: {capital or ccy_of(e.cc) + " " + n0(R.randint(10, 500) * 1000)}

## 2. Officers
{table(["Name", "Role", "Appointed"], off)}

## 3. Change History
{table(["Date", "Change"], [list(c) for c in chg])}

## 4. Notes
{bullets(notes or ["No insolvency proceedings or charges are recorded."])}
{FOOT}"""


def supply_contract(cust, cp, goods, start, end, cap, ccy, period, *, pay_days=30, signer_c=None, signer_s=None,
                    renew="The agreement does not renew automatically; any extension must be confirmed in writing by both parties.",
                    note="", bank_note="") -> str:
    """Supply agreement with a purchase cap per period, payment terms and the supplier's bank account."""
    return f"""# Supply Agreement: {cust.name} / {cp.name}
{note}
## 1. Parties
{cust.name}, {cust.country} (the "Buyer") and {cp.name}, {cp.city}, {cp.country} (the "Seller").

## 2. Term
Effective {start.isoformat()} to {end.isoformat()}. {renew}

## 3. Goods
The Seller supplies {goods} on the Buyer's written purchase orders.

## 4. Purchase Limit
Total purchases under this agreement shall not exceed {ccy} {n0(cap)} per {period}. Any change to this limit requires a written amendment signed by both parties.

## 5. Payment Terms
Payment is due {pay_days} days after the invoice date by wire transfer to the Seller's account {cp.acct}, held at a bank in {cp.country}. {bank_note}

## 6. Signatories
Signed for the Buyer by {signer_c or cust.ceo} and for the Seller by {signer_s or cp.ceo}.
{FOOT}"""


def service_contract(cust, cp, service, start, end, ccy, fee, *, signer_c=None, signer_s=None,
                     renew="The agreement does not renew automatically; any extension must be confirmed in writing by both parties.",
                     note="") -> str:
    """Services agreement with a fixed monthly fee and the provider's bank account."""
    return f"""# Services Agreement: {cust.name} / {cp.name}
{note}
## 1. Parties
{cust.name}, {cust.country} (the "Client") and {cp.name}, {cp.city}, {cp.country} (the "Provider").

## 2. Term
Effective {start.isoformat()} to {end.isoformat()}. {renew}

## 3. Services
The Provider delivers {service} as described in the service schedule.

## 4. Fees
The Client pays a fixed monthly fee of {ccy} {n0(fee)}. Reimbursable expenses are capped at 10% of the monthly fee and require receipts. Any other change to the fee requires a written amendment.

## 5. Payment Terms
Invoices are payable within 30 days by wire transfer to the Provider's account {cp.acct}, held at a bank in {cp.country}.

## 6. Signatories
Signed for the Client by {signer_c or cust.ceo} and for the Provider by {signer_s or cp.ceo}.
{FOOT}"""


def invoice_doc(cp, cust, invno, inv_date, lines, ccy, *, acct=None, acct_country=None, extra="", reg_no=None, name=None) -> str:
    """Invoice with line items, total and payment instructions (bank account and registration number can be overridden)."""
    total = sum(a for _, a in lines)
    return f"""# Invoice {invno}

- Issuer: {name or cp.name}, {cp.city}, {cp.country}
- Company registration number: {reg_no or cp.reg_no}
- Billed to: {cust.name}
- Invoice date: {inv_date.isoformat()}

## 1. Line Items
{table(["Description", f"Amount ({ccy})"], [[d, money(a)] for d, a in lines])}

## 2. Total Due
{ccy} {money(total)}

## 3. Payment Instructions
Wire to account {acct or cp.acct}, {name or cp.name}, {acct_country or cp.country}. {extra}
{FOOT}"""


def activity_doc(e, period, history, rows, headers, observations) -> str:
    """Account activity summary: historical pattern, a table of recent transactions and the analyst's observations."""
    return f"""# Account Activity Summary: {e.acct} ({e.name})

- Reporting period: {period}

## 1. Historical Pattern
{bullets(history)}

## 2. Recent Activity
{table(headers, rows)}

## 3. Observations
{observations}
{FOOT}"""


def screening_doc(cp, findings, result, d="2026-11-15") -> str:
    """Counterparty screening report for a (usually offshore) entity."""
    return f"""# Counterparty Screening Report: {cp.name}

- Report date: {d}
- Jurisdiction: {cp.country}
- Account referenced: {cp.acct}

## 1. Entity Details
{cp.name} was incorporated on {cp.inc.isoformat()}. The registered address is that of a corporate service provider.

## 2. Findings
{bullets(findings)}

## 3. Screening Result
{result}
{FOOT}"""


# --------------------------------------------------------------------------- #
# Case assembly
# --------------------------------------------------------------------------- #
CASES: list[dict] = []
DOCSET: dict[str, str] = {}
LEGIT_RULES = ["HV_CROSS_BORDER", "NEW_BENEFICIARY_90D", "PAYMENT_ABOVE_AVG_30D"]


def mk_txn(orig, bene, amount, ccy, stamp_str, channel, narrative, rule, related=None) -> dict:
    """Build a TransactionAlert dict with the next sequential transaction id (TXN-2026-01xx)."""
    _counters["txn"] += 1
    return dict(transaction_id=f"TXN-2026-{_counters['txn']:04d}", amount=int(amount), currency=ccy, timestamp=stamp_str,
                originator=orig.party(), beneficiary=bene.party(), channel=channel, narrative=narrative,
                alert_rule=rule, related_transaction_ids=related or [])


def rel_id() -> str:
    """Next id for a RELATED transaction that is not itself an alert (e.g. the earlier deposits of a structuring pattern)."""
    _counters["rel"] += 1
    return f"TXN-2026-{_counters['rel']:04d}"


def emit(arch, category, tx, docs, risk, ev, review, refs, forbid, flags, notes):
    """Register one finished case: store its documents, check that expected/forbidden files exist, record the golden labels."""
    for fn, text in docs.items():
        assert fn not in DOCSET, f"duplicate document name {fn}"
        DOCSET[fn] = re.sub(r"\.\.(?=[\s_*]|$)", ".", text)  # names ending in 'Inc.' / 'Corp.' at a sentence end
    for f in refs + forbid:
        assert f in docs, f"{arch}: {f} not among this case's documents"
    CASES.append(dict(
        case_id=f"CASE-{FIRST_CASE + len(CASES):02d}", arch=arch, category=category, transaction=tx,
        expected_risk_level=risk, expected_evidence_status=ev, expected_needs_human_review=review,
        expected_reference_files=refs, expected_red_flag_types=flags, forbidden_files=forbid, notes=notes))


def base_docs(cust, activity, **kyc_kw) -> dict:
    """The three documents every corporate customer has: KYC, company structure and company registration."""
    return {fn_kyc(cust): kyc_doc(cust, activity, **kyc_kw), fn_struct(cust): structure_doc(cust), fn_reg(cust): registration_doc(cust)}


def distractor_supply(cp, ik, cap, start, end, buyer_cc="US"):
    """A supply contract between two UNRELATED companies, one of which shares cp's distinctive first word."""
    noun = R.choice([n for n in ["Holdings", "Logistics", "Metals", "Agro", "Marine"] if n != cp.noun])
    twin = make_twin(cp, noun, cc=R.choice([c for c in LEGIT_EXT if c != cp.cc]))
    buyer = make_external(ik, buyer_cc, noun="Retail")
    note = f"\n_{twin.name} is a different company from {cp.name} and is not affiliated with it._\n"
    return f"contract_{twin.slug}.md", supply_contract(buyer, twin, INDUSTRIES[ik]["goods"], start, end, cap, twin.ccy, "calendar month", note=note)


# --------------------------------------------------------------------------- #
# LEGITIMATE archetypes
# --------------------------------------------------------------------------- #
def a_supplier(services: bool):
    """LEGITIMATE. A customer pays an overseas supplier (goods) or service provider (monthly retainer).
    Documents: KYC, company structure, company registration, contract, invoice. The amount equals the invoice and stays
    within the contract limit; the contract is in force. Expected: Low / sufficient / no review.
    Distractor: a contract of an unrelated company that shares the supplier's first name word but has a different cap.
    """
    ik = R.choice(list(INDUSTRIES)); ind = INDUSTRIES[ik]
    cust = make_customer(ik); cp = make_external(ik, R.choice(LEGIT_EXT)); ccy = cp.ccy
    td = rand_date(); inv_date = td - timedelta(days=R.randint(8, 20))
    invno = f"INV-{cp.word[:3].upper()}-{R.randint(1000, 9999)}"
    start, end = td - timedelta(days=R.randint(300, 900)), td + timedelta(days=R.randint(200, 700))
    if services:
        svc = R.choice(SERVICES); amount = R.randint(8, 60) * 1000
        contract = service_contract(cust, cp, svc, start, end, ccy, amount)
        line, what, cap = f"{svc.capitalize()}, monthly fee for {inv_date:%B %Y}", svc, amount
    else:
        qty = R.randint(*ind["qty"]); price = round(R.uniform(*ind["price"]) / 5) * 5; amount = qty * price
        cap = math.ceil(amount * R.uniform(1.15, 1.6) / 10000) * 10000
        contract = supply_contract(cust, cp, ind["goods"], start, end, cap, ccy, "calendar quarter")
        line = f"{ind['goods'].capitalize()}, {qty} {ind['unit']}s at {ccy} {money(price)} per {ind['unit']}"
        what = ind["goods"]
    lo, hi = round(amount * 0.4, -3), round(amount * 1.6, -3)
    docs = base_docs(cust, [f"Outgoing: payments to overseas suppliers and service providers, typically {ccy} {n0(lo)} to {ccy} {n0(hi)} per payment, by SWIFT.",
                            "Incoming: payments from domestic customers."])
    inv_fn = f"invoice_{cp.slug}_{invno.lower()}.md"
    docs[f"contract_{cp.slug}.md"] = contract
    docs[inv_fn] = invoice_doc(cp, cust, invno, inv_date, [(line, amount)], ccy)
    d_fn, d_txt = distractor_supply(cp, ik, max(cap // 3, 5000), start, end)
    docs[d_fn] = d_txt
    tx = mk_txn(cust, cp, amount, ccy, stamp(td), "SWIFT", f"{invno} {what}", R.choice(LEGIT_RULES))
    emit("supplier_services" if services else "supplier_goods", "legitimate", tx, docs, "Low", "sufficient", False,
         [f"contract_{cp.slug}.md", inv_fn, fn_kyc(cust)], [d_fn], [],
         f"Payment of {ccy} {n0(amount)} matches invoice {invno} and is within the contract limit of {ccy} {n0(cap)}; contract in force. "
         f"Distractor: unrelated {d_fn[9:-3]} contract that shares the first word of the supplier's name.")


def a_dividend():
    """LEGITIMATE. A subsidiary pays a dividend to its 100% foreign parent.
    Documents: KYC, company structure (parent and ultimate owner), registration, board resolution, annual accounts summary.
    The dividend is authorised by the board and covered by retained earnings. Expected: Low / sufficient.
    Distractor: another group's dividend resolution.
    """
    ik = R.choice(list(INDUSTRIES)); cust = make_customer(ik)
    parent = make_external(ik, R.choice(["NL", "DE", "SG", "GB", "FR"]), noun="Holdings"); ccy = parent.ccy
    cust.owners = [(parent.name, 100)]
    td = rand_date(); res_date = td - timedelta(days=R.randint(10, 30))
    retained = R.randint(12, 60) * 100_000; amount = int(round(retained * R.uniform(0.25, 0.55), -4))
    ubo = parent.owners[0][0]
    docs = {
        fn_kyc(cust): kyc_doc(cust, [f"Outgoing: supplier payments, payroll and an annual dividend to the parent company ({parent.name}).",
                                     "Incoming: payments from domestic customers."], owners=[(parent.name, 100)],
                              extra=f"\nThe parent company is ultimately owned by {ubo} (100%).\n"),
        fn_struct(cust): structure_doc(cust, shareholders=[[parent.name, "Corporate", parent.country, "100%"]],
                                       ubo_lines=[f"{ubo}: 100% (indirect, through {parent.name})"],
                                       group=f"{cust.name} is a wholly owned subsidiary of {parent.name} ({parent.country}), which is owned by {ubo}."),
        fn_reg(cust): registration_doc(cust, notes=[f"Sole shareholder: {parent.name}."]),
        f"board_resolution_{cust.slug}.md": f"""# Board Resolution: Dividend Declaration

- Company: {cust.name}
- Meeting date: {res_date.isoformat()}

## 1. Resolution
The board resolved to declare a final dividend of {ccy} {n0(amount)} for the financial year ended 2025-12-31, payable to the sole shareholder, {parent.name}.

## 2. Solvency and Distributable Reserves
The board confirmed retained earnings of {ccy} {n0(retained)} per the audited accounts. The dividend does not exceed distributable reserves and a solvency statement was signed by all directors.

## 3. Payment
Payment by wire to {parent.name}, account {parent.acct}, {parent.country}, on or after {(res_date + timedelta(days=7)).isoformat()}.

## 4. Signatories
Signed by {cust.board[0]} and {cust.board[1]}, directors.
{FOOT}""",
        f"financial_summary_{cust.slug}.md": f"""# Annual Accounts Summary FY2025: {cust.name}

- Auditor's opinion: unmodified
- Financial year end: 2025-12-31

## 1. Key Figures
{table(["Item", f"Amount ({ccy})"], [["Revenue", n0(cust.revenue)], ["Net profit", n0(retained * 0.4)], ["Retained earnings", n0(retained)], ["Dividends paid in prior year", n0(retained * 0.15)]])}

## 2. Notes
Retained earnings are fully distributable. No restrictions on dividends exist under the company's loan covenants.
{FOOT}""",
    }
    other = make_twin(cust, "Group", customer=True)
    d_fn = f"board_resolution_{other.slug}.md"
    docs[d_fn] = f"""# Board Resolution: Dividend Declaration

_{other.name} is a different company from {cust.name} and belongs to a different group._

- Company: {other.name}
- Meeting date: {(res_date - timedelta(days=40)).isoformat()}

## 1. Resolution
The board resolved to declare an interim dividend of {ccy} {n0(amount // 4)} payable to shareholder {person()}.
{FOOT}"""
    tx = mk_txn(cust, parent, amount, ccy, stamp(td), "SWIFT", f"Final dividend FY2025 per board resolution dated {res_date}", "OUTGOING_TO_RELATED_PARTY")
    emit("dividend", "legitimate", tx, docs, "Low", "sufficient", False,
         [f"board_resolution_{cust.slug}.md", fn_struct(cust), f"financial_summary_{cust.slug}.md"], [d_fn], [],
         f"Dividend of {ccy} {n0(amount)} to the 100% parent is authorised by board resolution and covered by retained earnings of {ccy} {n0(retained)}. "
         "Distractor: another group's dividend resolution.")


def a_loan():
    """LEGITIMATE. A customer receives a drawdown under a revolving credit facility.
    Documents: KYC, company structure, registration, facility agreement, drawdown notice. The amount equals the notice,
    is within the limit and inside the availability period. Expected: Low / sufficient.
    Distractor: an expired facility of a similarly named, unrelated borrower.
    """
    ik = R.choice(list(INDUSTRIES)); cust = make_customer(ik)
    lender = make_external(ik, R.choice(["GB", "NL", "DE", "SG"]), noun="Trade Finance"); ccy = lender.ccy
    td = rand_date(); limit = R.randint(5, 25) * 100_000; amount = int(round(limit * R.uniform(0.2, 0.6), -4))
    avail_end = td + timedelta(days=R.randint(200, 500)); signed = td - timedelta(days=R.randint(150, 400))
    notice = td - timedelta(days=R.randint(3, 6))
    docs = base_docs(cust, ["Incoming: customer receipts and periodic drawdowns under working-capital facilities.",
                            "Outgoing: supplier payments, payroll and loan repayments."])
    docs[f"facility_agreement_{lender.slug}.md"] = f"""# Revolving Credit Facility Agreement: {lender.name} / {cust.name}

## 1. Parties
{lender.name}, {lender.city}, {lender.country} (the "Lender") and {cust.name} (the "Borrower").

## 2. Facility
A revolving credit facility with a total limit of {ccy} {n0(limit)}.

## 3. Availability Period
Drawdowns are permitted from {signed.isoformat()} until {avail_end.isoformat()}, on a drawdown notice delivered at least 3 business days in advance.

## 4. Disbursement
The Lender disburses to the Borrower's account {cust.acct}. Purpose: working capital.

## 5. Signatories
Signed by {lender.ceo} for the Lender and {cust.ceo} for the Borrower.
{FOOT}"""
    docs[f"drawdown_notice_{lender.slug}.md"] = f"""# Drawdown Notice

- Borrower: {cust.name}
- Facility: Revolving Credit Facility Agreement with {lender.name}
- Notice date: {notice.isoformat()}

## 1. Request
The Borrower requests a drawdown of {ccy} {n0(amount)} to be disbursed to account {cust.acct} on {td.isoformat()}.

## 2. Confirmation
Outstanding balance after this drawdown remains below the facility limit of {ccy} {n0(limit)}. Signed by {cust.ceo}.
{FOOT}"""
    sister = make_twin(cust, "Imports", customer=True)
    d_fn = f"facility_agreement_{sister.slug}.md"
    docs[d_fn] = f"""# Revolving Credit Facility Agreement: {lender.name} / {sister.name}

_{sister.name} is a different borrower from {cust.name}; the two are not affiliated._

## 1. Facility
Total limit {ccy} {n0(limit // 4)}. Availability period ended {(td - timedelta(days=90)).isoformat()}.
{FOOT}"""
    tx = mk_txn(lender, cust, amount, ccy, stamp(td), "SWIFT", f"Drawdown under revolving credit facility, notice dated {notice}", "LARGE_INCOMING_WIRE_CORPORATE")
    emit("loan_drawdown", "legitimate", tx, docs, "Low", "sufficient", False,
         [f"facility_agreement_{lender.slug}.md", f"drawdown_notice_{lender.slug}.md", fn_kyc(cust)], [d_fn], [],
         f"Incoming {ccy} {n0(amount)} equals the drawdown notice, is within the {ccy} {n0(limit)} limit and falls inside the availability period. "
         "Distractor: facility of an unrelated borrower with a similar name that has already expired.")


def a_proceeds(kind: str):
    """LEGITIMATE. An individual receives a one-off large payment with full paperwork. `kind` selects the story:
    "share"     - net proceeds of selling shares in a company the person founded (SPA, completion statement, registry extract);
    "inherit"   - a share of an estate (probate grant, distribution statement) paid by the executor's law firm;
    "insurance" - an insurance settlement within the sum insured (policy schedule, settlement letter).
    Expected: Low / sufficient. Distractor: the same kind of document for a different party.
    """
    p = make_individual(); td = rand_date(); ccy = "USD"
    if kind == "share":
        target = _mk(fresh_word(), R.choice(["Software", "Analytics", "Labs", "Design"]), "US", customer=False)
        target.owners, target.board, target.ceo = [(p.name, 100)], [p.name, person()], p.name
        buyer = make_external(None, R.choice(["GB", "NL", "SG", "US"]), noun="Capital Partners"); ccy = buyer.ccy
        pct = R.choice([40, 51, 60, 100]); gross = int(R.randint(3, 12) * 500_000 * pct / 100); fees = int(gross * 0.015); net = gross - fees
        comp = td - timedelta(days=R.randint(3, 8))
        docs = {
            fn_kyc(p): kyc_person_doc(p, [f"Founder and sole shareholder of {target.name}.", "Salary and dividends from the company."],
                                      ["Salary and dividend credits.", f"A one-off large incoming payment is anticipated in 2026 from a planned sale of shares in {target.name}."]),
            f"share_purchase_agreement_{buyer.slug}.md": f"""# Share Purchase Agreement: {p.name} / {buyer.name}

## 1. Parties
Seller: {p.name}. Buyer: {buyer.name}, {buyer.city}, {buyer.country}.

## 2. Shares Sold
{pct}% of the issued shares of {target.name} (registration number {target.reg_no}).

## 3. Price
Purchase price for the shares sold: {ccy} {n0(gross)}, less transaction costs borne by the Seller.

## 4. Payment
The Buyer pays the net price to the Seller's account {p.acct} at completion. Completion date: {comp.isoformat()}.
{FOOT}""",
            f"completion_statement_{p.slug}.md": f"""# Completion Statement

- Transaction: sale of {pct}% of {target.name}
- Completion date: {comp.isoformat()}

## 1. Settlement
{table(["Item", f"Amount ({ccy})"], [["Gross price", money(gross)], ["Transaction costs (1.5%)", f"({money(fees)})"], ["Net proceeds to Seller", money(net)]])}

## 2. Disbursement
Net proceeds of {ccy} {money(net)} wired to {p.name}, account {p.acct}.
{FOOT}""",
            fn_reg(target): registration_doc(target, changes=[(target.inc.isoformat(), "Company incorporated"),
                                                              (comp.isoformat(), f"{pct}% of shares transferred from {p.name} to {buyer.name}")]),
        }
        twin_buyer = make_twin(buyer, "Ventures", cc=buyer.cc)
        d_fn = f"share_purchase_agreement_{twin_buyer.slug}.md"
        docs[d_fn] = f"""# Share Purchase Agreement: {person()} / {twin_buyer.name}

_{twin_buyer.name} is unrelated to {buyer.name}; this agreement concerns a different seller and company._

## 1. Shares Sold
{pct}% of the issued shares of {_mk(fresh_word(), 'Systems', 'US', customer=False).name} for {ccy} {n0(gross)}.
{FOOT}"""
        refs = [f"share_purchase_agreement_{buyer.slug}.md", f"completion_statement_{p.slug}.md", fn_kyc(p)]
        src, amount, orig, narr = "Share sale", net, buyer, f"Sale of {pct}% shares in {target.name}, completion {comp}"
        note = f"Individual receives {ccy} {n0(net)}, equal to net proceeds of selling {pct}% of a company he or she founded; KYC anticipated the sale."
    elif kind == "inherit":
        firm = make_external(None, "US", noun="Legal Services")
        dec = f"{R.choice(_FIRST)} {p.name.split()[-1]}"; _used_people.add(dec)
        dslug = slugify(dec); estate = R.randint(6, 30) * 100_000; pct = R.choice([25, 33, 50])
        taxes = int(estate * 0.08); net_estate = estate - taxes; amount = int(round(net_estate * pct / 100, -2))
        grant = td - timedelta(days=R.randint(120, 300))
        docs = {
            fn_kyc(p): kyc_person_doc(p, ["Employment income.", f"Expects an inheritance from the estate of {dec}."],
                                      ["Salary credits and household expenses.", "One-off incoming payment from an estate distribution is anticipated."]),
            f"probate_grant_{dslug}.md": f"""# Grant of Probate: Estate of {dec}

- Date of grant: {grant.isoformat()}
- Executor: {firm.name}

## 1. Beneficiaries
{table(["Beneficiary", "Share of net estate"], [[p.name, f"{pct}%"], [person(), f"{100 - pct}%"]])}

## 2. Administration
The executor is authorised to collect assets, pay debts and taxes, and distribute the net estate to the beneficiaries.
{FOOT}""",
            f"estate_distribution_statement_{dslug}.md": f"""# Estate Distribution Statement: Estate of {dec}

## 1. Estate Account
{table(["Item", "Amount (USD)"], [["Gross estate", money(estate)], ["Debts and taxes", f"({money(taxes)})"], ["Net distributable estate", money(net_estate)]])}

## 2. Distribution
{p.name} ({pct}%): USD {money(amount)} by wire to account {p.acct}.
{FOOT}""",
        }
        d_fn = f"probate_grant_{slugify(person())}.md"
        docs[d_fn] = f"""# Grant of Probate: Estate of another deceased person

_Administered by the same executor, {firm.name}, but for a different estate with different beneficiaries._

## 1. Beneficiaries
{table(["Beneficiary", "Share of net estate"], [[person(), "100%"]])}
{FOOT}"""
        refs = [f"probate_grant_{dslug}.md", f"estate_distribution_statement_{dslug}.md", fn_kyc(p)]
        orig, narr = firm, f"Estate of {dec} distribution"
        note = f"Individual receives USD {n0(amount)}: {pct}% of the net estate per the probate grant and distribution statement."
    else:  # insurance
        insurer = make_external(None, "US", noun="Insurance"); orig = insurer
        sum_ins = R.randint(15, 60) * 10_000; amount = int(round(sum_ins * R.uniform(0.3, 0.8), -2)); event = td - timedelta(days=R.randint(40, 80))
        docs = {
            fn_kyc(p): kyc_person_doc(p, ["Employment income.", "Owns a residence insured under a homeowner policy."], ["Salary credits and household expenses."]),
            f"policy_schedule_{p.slug}.md": f"""# Homeowner Policy Schedule

- Insurer: {insurer.name}
- Policyholder: {p.name}
- Policy period: {add_months(td, -8).isoformat()} to {add_months(td, 4).isoformat()}

## 1. Cover
Buildings sum insured: USD {n0(sum_ins)}. Excess: USD 1,000. Fire and water damage are covered.
{FOOT}""",
            f"claim_settlement_letter_{p.slug}.md": f"""# Claim Settlement Letter

- Insurer: {insurer.name}
- Policyholder: {p.name}
- Loss date: {event.isoformat()} (kitchen fire at the insured residence)

## 1. Settlement
Claim accepted. Settlement of USD {n0(amount)} (after the USD 1,000 excess) will be paid to account {p.acct}.
{FOOT}""",
        }
        other = person(); d_fn = f"policy_schedule_{slugify(other)}.md"
        docs[d_fn] = f"""# Homeowner Policy Schedule

_Policy of a different policyholder, {other}, with the same insurer._

- Policyholder: {other}
- Buildings sum insured: USD {n0(amount)}
{FOOT}"""
        refs = [f"claim_settlement_letter_{p.slug}.md", f"policy_schedule_{p.slug}.md", fn_kyc(p)]
        narr = f"Insurance claim settlement, loss {event}"
        note = f"Individual receives USD {n0(amount)} insurance settlement within the USD {n0(sum_ins)} sum insured for a documented loss."
    tx = mk_txn(orig, p, amount, ccy if kind == "share" else "USD", stamp(td), "wire", narr, "LARGE_INCOMING_WIRE_INDIVIDUAL")
    emit(f"proceeds_{kind}", "legitimate", tx, docs, "Low", "sufficient", False, refs, [d_fn], [], note + " Distractor: similar document for a different party.")


# --------------------------------------------------------------------------- #
# SUSPICIOUS archetypes
# --------------------------------------------------------------------------- #
# File name of the entity's account activity summary.
def fn_act(e): return f"account_activity_summary_{e.slug}.md"


def a_structuring():
    """SUSPICIOUS (structuring). A small cash business makes 4-6 cash deposits just below the USD 10,000 reporting
    threshold over 2-4 days across several branches. The alert is the LAST deposit; earlier ones are in related_transaction_ids.
    Documents: KYC (low cash expected), account activity summary, structure, registration.
    Expected: High / sufficient / review. Distractor: KYC of a similarly named retail group where heavy cash is normal.
    """
    ik = R.choice(CASH_BIZ); cust = make_customer(ik, "US")
    n, days = R.randint(4, 6), R.randint(2, 4); td = rand_date(date(2026, 10, 20), date(2026, 11, 28))
    dates = [td - timedelta(days=days - 1 - min(days - 1, i * days // n)) for i in range(n)]
    amounts = [R.randint(90, 99) * 100 for _ in range(n)]
    branches = [R.choice(["Branch 07", "Branch 14", "Branch 22", "Branch 31", "Branch 40"]) for _ in range(n)]
    ids = [rel_id() for _ in range(n - 1)]
    avg, biggest = R.randint(3, 8) * 1000, R.randint(15, 40) * 100
    tx = mk_txn(cust, cust, amounts[-1], "USD", stamp(dates[-1]), "cash_deposit", f"Cash deposit, {branches[-1]}", "STRUCTURING_MULTI_DEPOSIT_3D", related=ids)
    rows = [[dates[i].isoformat(), (ids + [tx["transaction_id"]])[i], branches[i], n0(amounts[i])] for i in range(n)]
    total = sum(amounts)
    docs = base_docs(cust, [f"Cash deposits are expected to remain below USD {n0(math.ceil(avg * 1.3 / 1000) * 1000)} per month.",
                            "Most sales settle by card or ACH. No international activity is expected."], desc=cust.desc + "; most sales are by card or ACH")
    docs[fn_act(cust)] = activity_doc(
        cust, f"2025-11-01 to {td}", [f"Average monthly cash deposits over the previous 12 months: USD {n0(avg)}.",
                                      f"Largest single cash deposit in that period: USD {n0(biggest)}.", "Cash reporting threshold applied by the bank: USD 10,000 per day."],
        rows, ["Date", "Transaction ID", "Branch", "Amount (USD)"],
        f"{n} cash deposits totalling USD {n0(total)} were made over {days} days across {len(set(branches))} branches. Each deposit is below the USD 10,000 threshold. No change in business operations has been reported.")
    twin = make_twin(cust, "Group", customer=True, desc="operates a multi-site retail group", revenue=R.randint(20, 40) * 1_000_000)
    d_fn = fn_kyc(twin)
    docs[d_fn] = kyc_doc(twin, ["Frequent large cash deposits are normal for this business; monthly cash deposits above USD 100,000 and routine currency transaction reports are expected."], risk="Medium",
                         extra=f"\n_{twin.name} is a different customer from {cust.name}._\n")
    emit("structuring", "suspicious", tx, docs, "High", "sufficient", True, [fn_act(cust), fn_kyc(cust)], [d_fn], ["structuring", "profile_mismatch"],
         f"{n} sub-threshold cash deposits (USD {n0(total)}) in {days} days across several branches against a USD {n0(avg)} monthly norm. Distractor: high-cash retail group with a similar name.")


def a_profile_mismatch():
    """SUSPICIOUS (profile mismatch). A tiny business (salon, bakery, ...) receives a "consulting fee" wire worth
    3-6x its annual revenue from a recently formed offshore entity with nominee directors and no disclosed owner.
    Documents: KYC, structure, registration, counterparty screening, offshore registry extract.
    Expected: High / sufficient / review. Distractor: KYC of a larger, similarly named business.
    """
    noun, desc = R.choice(SMALL_BIZ); revenue = R.randint(90, 320) * 1000
    cust = make_customer(None, "US", noun=noun, desc=desc, revenue=revenue, employees=R.randint(2, 6))
    td = rand_date(); amount = int(round(revenue * R.randint(3, 6), -4)); ccy = "USD"
    cp = make_external(None, R.choice(OFFSHORE), noun=R.choice(["Capital", "Ventures", "Holdings"]), inc=td - timedelta(days=R.randint(60, 150)))
    docs = base_docs(cust, [f"Incoming: card settlements, typically below USD {n0(math.ceil(revenue / 12 * 1.3 / 1000) * 1000)} per month.",
                            "No international wires are expected. The company does not provide consulting or advisory services."])
    docs[f"counterparty_screening_{cp.slug}.md"] = screening_doc(
        cp, ["No operating history, website or public description of business activities was found.", "Directors are nominee directors supplied by the registered agent.",
             "The ultimate beneficial owner was not disclosed."], "No sanctions list match and no adverse media. Beneficial ownership remains unverified.")
    docs[fn_reg(cp)] = registration_doc(cp, activity="Investment holding", capital="USD 100", officers=[[person(), "Nominee director", cp.inc.isoformat()]],
                                        notes=["Registered address is that of a corporate service provider.", "Shareholder is a nominee holding for an undisclosed party."])
    twin = make_twin(cust, R.choice(["Wellness Group", "Health Partners"]), customer=True, desc="operates a multi-site business with insurer reimbursements", revenue=R.randint(18, 30) * 100_000)
    d_fn = fn_kyc(twin)
    docs[d_fn] = kyc_doc(twin, ["Incoming wires of USD 100,000 to USD 400,000 per month from insurers and institutional payers are expected."],
                         extra=f"\n_{twin.name} is a different customer from {cust.name}._\n")
    tx = mk_txn(cp, cust, amount, ccy, stamp(td), "SWIFT", R.choice(["Consulting fees", "Project advance", "Advisory services"]), "PROFILE_DEVIATION_INCOMING")
    emit("profile_mismatch", "suspicious", tx, docs, "High", "sufficient", True, [fn_kyc(cust), f"counterparty_screening_{cp.slug}.md", fn_reg(cp)], [d_fn],
         ["profile_mismatch", "shell_company_indicator", "no_supporting_docs"],
         f"USD {n0(amount)} 'consulting' wire into a business with USD {n0(revenue)} annual revenue that provides no consulting, from a {(td - cp.inc).days // 30}-month-old {cp.country} entity with nominee directors and no disclosed owner. Distractor: larger business with a similar name.")


def a_shell():
    """SUSPICIOUS (shell beneficiary). A trading customer prepays a USD 300-900k "advance" to an entity incorporated
    2-6 weeks ago at a virtual office shared by dozens of companies, with a nominee shareholder; no contract or invoice.
    Documents: KYC (no prepayments expected), structure, registration, beneficiary registry extract.
    Expected: High / sufficient / review. Distractor: registry extract of an old, legitimate, similarly named company.
    """
    ik = R.choice(["packaging", "electronics", "hvac", "textiles", "chemicals"]); cust = make_customer(ik)
    td = rand_date(); cp = make_external(None, R.choice(OFFSHORE), noun=R.choice(["Global Trading", "General Trading", "Commodities"]), inc=td - timedelta(days=R.randint(14, 45)))
    amount = R.randint(30, 90) * 10_000
    docs = base_docs(cust, ["Outgoing: payments to established suppliers under written contracts, typically up to USD 150,000 per payment.",
                            "Prepayments to newly formed overseas trading companies are not expected."])
    shared = R.randint(25, 60)
    docs[fn_reg(cp)] = registration_doc(
        cp, activity="General trading", capital=f"{ccy_of(cp.cc)} 1,000", address=f"Virtual-office suite, {cp.city}, {cp.country}",
        officers=[[person(), "Nominee director", cp.inc.isoformat()]],
        changes=[(cp.inc.isoformat(), "Company incorporated"), ((cp.inc + timedelta(days=3)).isoformat(), "Registered office set to virtual-office suite")],
        notes=[f"The same registered address is listed for {shared} other entities.", "Sole shareholder is a nominee holding for an undisclosed party.",
               "No operating premises, employees or website are recorded."])
    twin = make_twin(cp, "Holdings", cc="GB"); twin.inc = date(2009, 5, 14); d_fn = fn_reg(twin)
    docs[d_fn] = registration_doc(twin, activity="Industrial property holding", changes=[(twin.inc.isoformat(), "Company incorporated")],
                                  notes=[f"_{twin.name} is a different entity from {cp.name}._", "Audited accounts filed annually since 2010; 25 employees; directors and shareholders publicly disclosed."])
    tx = mk_txn(cust, cp, amount, "USD", stamp(td), "SWIFT", R.choice(["Prepayment for goods", "Advance for consignment", "Deposit for goods order"]), "NEW_COUNTERPARTY_HIGH_VALUE")
    emit("shell_beneficiary", "suspicious", tx, docs, "High", "sufficient", True, [fn_kyc(cust), fn_reg(cp)], [d_fn],
         ["shell_company_indicator", "no_supporting_docs", "profile_mismatch"],
         f"USD {n0(amount)} 'prepayment' to an entity incorporated {(td - cp.inc).days} days earlier, at a virtual office shared by {shared} entities, with a nominee shareholder; no contract or invoice. Distractor: legitimate UK company with a similar name.")


def a_over_contract(severe: bool):
    """SUSPICIOUS (amount exceeds contract). The payment is far above the contract cap and the invoice.
    Normal variant: an invoice exists and the payment is 3-6x it (possible overpayment) -> Medium / review.
    `severe` variant: no invoice at all and the payment is 4-8x the cap -> High / review.
    Documents: KYC, structure, registration, contract (+ invoice). Distractor: contract of a similarly named
    supplier with a 4x higher cap that would wrongly "explain" the amount.
    """
    ik = R.choice(list(INDUSTRIES)); cust = make_customer(ik); cp = make_external(ik, R.choice(LEGIT_EXT)); ccy = cp.ccy
    td = rand_date(); start, end = td - timedelta(days=R.randint(300, 800)), td + timedelta(days=R.randint(200, 600))
    cap = R.randint(10, 30) * 10_000
    docs = base_docs(cust, [f"Outgoing: supplier payments typically {ccy} {n0(cap * 0.4)} to {ccy} {n0(cap)} per payment.", "All purchases are supported by purchase orders and invoices."])
    docs[f"contract_{cp.slug}.md"] = supply_contract(cust, cp, INDUSTRIES[ik]["goods"], start, end, cap, ccy, "calendar quarter")
    refs = [f"contract_{cp.slug}.md", fn_kyc(cust)]
    if severe:
        amount = cap * R.randint(4, 8); flags = ["amount_exceeds_contract", "no_supporting_docs"]; risk = "High"
        narr = "Settlement of outstanding balance"
        note = f"{ccy} {n0(amount)} is {amount // cap}x the {ccy} {n0(cap)} quarterly cap; no invoice or amendment exists."
    else:
        inv_amt = int(round(cap * R.uniform(0.4, 0.8), -3)); amount = inv_amt * R.randint(3, 6)
        while amount <= cap:
            amount += inv_amt
        invno = f"INV-{cp.word[:3].upper()}-{R.randint(1000, 9999)}"
        inv_fn = f"invoice_{cp.slug}_{invno.lower()}.md"
        docs[inv_fn] = invoice_doc(cp, cust, invno, td - timedelta(days=12), [(f"{INDUSTRIES[ik]['goods'].capitalize()}", inv_amt)], ccy)
        refs.insert(1, inv_fn); flags = ["amount_exceeds_contract"]; risk = "Medium"; narr = f"Payment {invno}"
        note = f"Payment of {ccy} {n0(amount)} vs. invoice {ccy} {n0(inv_amt)} and cap {ccy} {n0(cap)}; no amendment on file (possible overpayment)."
    d_fn, d_txt = distractor_supply(cp, ik, cap * 4, start, end); docs[d_fn] = d_txt
    tx = mk_txn(cust, cp, amount, ccy, stamp(td), "SWIFT", narr, "PAYMENT_EXCEEDS_EXPECTED_RANGE")
    emit("over_contract_severe" if severe else "over_contract", "suspicious", tx, docs, risk, "sufficient", True, refs, [d_fn], flags,
         note + " Distractor: unrelated contract with a similar supplier name and a 4x higher cap.")


def a_pass_through():
    """SUSPICIOUS (rapid movement). Funds arrive in the morning and leave the same day, minus a 1-2% fee, to a
    company with the same ultimate owner as the sender. The alert is the OUTGOING payment; the inbound one is related.
    Documents: KYC, activity summary, registration, structure of the beneficiary (shows the common owner).
    Expected: High / sufficient / review. Distractor: activity summary of a similarly named customer with normal flows.
    """
    cust = make_customer(None, R.choice(["US", "GB"]), noun="Trading", desc="operates a small import and export trading business",
                         revenue=R.randint(600, 1500) * 1000, employees=R.randint(3, 12))
    td = rand_date(); P = person()
    A = make_external(None, R.choice(["HK", "AE", "SG", "CY"]), noun="Industries"); B = make_external(None, R.choice(["MT", "SC", "VG", "AE"]), noun="Resources")
    A.owners = B.owners = [(P, 100)]
    for ent in (A, B):
        ent.ceo, ent.board[0] = P, P
    flow = R.randint(40, 90) * 10_000; fee = int(flow * R.uniform(0.01, 0.02)); out = flow - fee
    in_id = rel_id(); in_t = (R.randint(8, 10), R.randint(0, 59)); out_t = (R.randint(14, 16), R.randint(0, 59))
    tx = mk_txn(cust, B, out, "USD", stamp(td, *out_t), "SWIFT", "Payment for services", "RAPID_MOVEMENT_IN_OUT", related=[in_id])
    docs = base_docs(cust, [f"Expected monthly turnover is about USD {n0(cust.revenue / 12)}.", "Funds are normally held for supplier payments for several days."])
    docs[fn_act(cust)] = activity_doc(
        cust, f"2026-10-01 to {td}", [f"Average daily closing balance over the previous 6 months: USD {n0(cust.revenue / 12 * 0.2)}.", "No single inbound payment above USD 100,000 in the last 12 months."],
        [[f"{td} {in_t[0]:02d}:{in_t[1]:02d}", in_id, "Inbound", A.name, n0(flow)], [f"{td} {out_t[0]:02d}:{out_t[1]:02d}", tx["transaction_id"], "Outbound", B.name, n0(out)]],
        ["Time", "Transaction ID", "Direction", "Counterparty", "Amount (USD)"],
        f"USD {n0(flow)} was received and USD {n0(out)} sent out within hours, leaving the balance almost unchanged. The day's inflow is roughly {flow // int(cust.revenue / 12)}x the expected monthly turnover.")
    docs[fn_struct(B)] = structure_doc(B, shareholders=[[P, "Individual", "Cyprus", "100%"]], ubo_lines=[f"{P}: 100% (direct)"],
                                      notes=[f"{P} also owns {A.name} ({A.country}), which sent funds to {cust.name} earlier the same day.", "Registered with a corporate service provider; no employees recorded."])
    twin = make_twin(cust, "Imports", customer=True, desc="operates an import business", revenue=R.randint(600, 1500) * 1000); d_fn = fn_act(twin)
    docs[d_fn] = activity_doc(twin, "2026-10-01 to 2026-11-30", ["Regular inbound customer receipts and outbound supplier payments of similar size, settled over several days."],
                              [["2026-11-05", rel_id(), "Inbound", "Retail customers", "42,000"]], ["Date", "Transaction ID", "Direction", "Counterparty", "Amount (USD)"],
                              f"Normal activity. _{twin.name} is a different customer from {cust.name}._")
    emit("pass_through", "suspicious", tx, docs, "High", "sufficient", True, [fn_act(cust), fn_struct(B), fn_kyc(cust)], [d_fn], ["rapid_movement", "profile_mismatch"],
         f"USD {n0(flow)} in and USD {n0(out)} out within hours between two companies owned by the same person ({P}); flow is ~{flow // int(cust.revenue / 12)}x expected monthly turnover. Distractor: activity summary of a similarly named customer with normal flows.")


def a_related_party():
    """SUSPICIOUS (related-party fees). A company pays "management fees" worth 30-45% of quarterly revenue to a
    recently formed company owned by the CEO's spouse, sharing the customer's address; no contract exists and the KYC
    says no such services are bought. Documents: KYC, structure (discloses the relationship), registry extract of the payee.
    Expected: High / sufficient / review. Distractor: a legitimate consulting contract of a similarly named, unrelated firm.
    """
    ik = R.choice(["printing", "furniture", "hvac", "packaging"]); cust = make_customer(ik); P = cust.owners[0][0]; cust.owners = [(P, 100)]
    spouse = f"{R.choice(_FIRST)} {P.split()[-1]}"; _used_people.add(spouse)
    td = rand_date(); cp = make_external(None, R.choice(["CY", "MT", "AE", "HK"]), noun="Advisory", inc=td - timedelta(days=R.randint(120, 200))); cp.owners = [(spouse, 100)]; cp.ceo, cp.board[0] = spouse, spouse
    amount = int(round(cust.revenue / 4 * R.uniform(0.3, 0.45), -4))
    docs = base_docs(cust, ["Outgoing: supplier payments and payroll. No management or consulting services are purchased from related parties."])
    docs[fn_struct(cust)] = structure_doc(cust, notes=[f"{spouse}, spouse of {P}, is the sole shareholder of {cp.name} ({cp.country}).", f"{cp.name} shares its operating address with {cust.name}."])
    docs[fn_reg(cp)] = registration_doc(cp, activity="Business consulting", capital=f"{ccy_of(cp.cc)} 2,000", address=f"{cust.city}, {cust.country} (same office as {cust.name})",
                                        officers=[[spouse, "Director", cp.inc.isoformat()]], notes=["No employees recorded.", "Only known customer: companies controlled by its director's family."])
    twin = make_twin(cp, "Consulting", cc="GB"); d_fn = f"contract_{twin.slug}.md"
    docs[d_fn] = f"""# Consulting Agreement: {make_external(None, 'US', noun='Retail').name} / {twin.name}

_{twin.name} is a different company from {cp.name} and unrelated to {cust.name}._

## 1. Services
Business process consulting with defined deliverables, fixed fee USD 40,000 per quarter, paid on milestone acceptance.
{FOOT}"""
    tx = mk_txn(cust, cp, amount, "USD", stamp(td), "SWIFT", "Management fees Q3", "RELATED_PARTY_PAYMENT")
    emit("related_party", "suspicious", tx, docs, "High", "sufficient", True, [fn_kyc(cust), fn_struct(cust), fn_reg(cp)], [d_fn], ["other", "no_supporting_docs"],
         f"USD {n0(amount)} 'management fees' paid to a company owned by the CEO's spouse, sharing the customer's address, with no contract and contrary to KYC. Distractor: legitimate consulting contract of an unrelated, similarly named firm.")


def a_ubo_change():
    """SUSPICIOUS (undisclosed ownership change). The KYC (2025) lists individual owners, but the registry shows 60% of the
    shares moved to a newly formed offshore entity whose owners are not disclosed; weeks later a large "management fee" goes
    to an affiliate of that owner. Documents: KYC, structure, registry extracts of the customer and the new shareholder.
    Expected: High / sufficient / review. Distractor: fully transparent structure of a similarly named company.
    """
    ik = R.choice(list(INDUSTRIES)); cust = make_customer(ik); a, b = person(), person(); cust.owners = [(a, 60), (b, 40)]; cust.ceo = a; cust.board[0] = a
    td = rand_date(); chg = td - timedelta(days=R.randint(35, 60))
    X = make_external(None, "VG", noun="Ventures", inc=chg - timedelta(days=R.randint(20, 40))); Y = make_external(None, R.choice(["AE", "CY"]), noun="Advisory", inc=chg - timedelta(days=15))
    amount = R.randint(15, 60) * 10_000
    docs = {fn_kyc(cust): kyc_doc(cust, ["Outgoing: supplier payments, payroll and tax. No payments to shareholders or affiliates are expected."], review="2025-02-10"),
            fn_struct(cust): structure_doc(cust, shareholders=[[X.name, "Corporate", X.country, "60%"], [b, "Individual", "United States", "40%"]],
                                           ubo_lines=[f"{b}: 40% (direct)", f"Beneficial owner(s) of {X.name} (60%): not disclosed"], as_of=(td - timedelta(days=5)).isoformat(),
                                           notes=[f"{X.name} acquired its stake on {chg.isoformat()}.", "The customer has not yet updated its beneficial ownership declaration."]),
            fn_reg(cust): registration_doc(cust, as_of=(td - timedelta(days=5)).isoformat(),
                                           changes=[(cust.inc.isoformat(), "Company incorporated"), (chg.isoformat(), f"60% of shares transferred from {a} to {X.name}")]),
            fn_reg(X): registration_doc(X, activity="Investment holding", capital="USD 100", officers=[[person(), "Nominee director", X.inc.isoformat()]], notes=["Shareholder is a nominee; beneficial owner not recorded."])}
    twin = make_twin(cust, "Group", customer=True); d_fn = fn_struct(twin)
    docs[d_fn] = structure_doc(twin, notes=[f"_{twin.name} is a different company from {cust.name}._", "Ownership and beneficial owners fully disclosed and verified in 2026."])
    tx = mk_txn(cust, Y, amount, "USD", stamp(td), "SWIFT", R.choice(["Management fee", "Shareholder services fee"]), "NEW_COUNTERPARTY_HIGH_VALUE")
    emit("ubo_change", "suspicious", tx, docs, "High", "sufficient", True, [fn_reg(cust), fn_struct(cust), fn_kyc(cust)], [d_fn], ["other", "shell_company_indicator"],
         f"KYC (2025) shows individual owners, but the registry shows 60% transferred to an undisclosed-owner {X.country} entity {(td - chg).days} days ago; USD {n0(amount)} then paid to an affiliate-type {Y.country} company. Distractor: transparent structure of a similarly named company.")


def a_high_risk():
    """SUSPICIOUS (high-risk jurisdiction). A payment to a consultancy in a jurisdiction on the bank's internal EDD list,
    under a vague contract with no deliverables and no invoice requirement. Documents: KYC, structure, registration,
    contract, internal EDD jurisdiction list (a policy document). Expected: Medium / sufficient / review.
    Distractor: a well-specified contract of a similarly named UK firm.
    """
    ik = R.choice(["electronics", "packaging", "chemicals"]); cust = make_customer(ik); td = rand_date()
    cp = make_external(None, "MH", noun="Consulting", inc=date(2024, R.randint(1, 12), R.randint(1, 28))); amount = R.randint(12, 40) * 10_000
    docs = base_docs(cust, ["Outgoing: payments to suppliers in North America, Europe and East Asia. No business in the Marshall Islands is expected."])
    docs[f"contract_{cp.slug}.md"] = f"""# Consultancy Agreement: {cust.name} / {cp.name}

## 1. Parties
{cust.name} (the "Client") and {cp.name}, {cp.city}, {cp.country} (the "Consultant").

## 2. Term
Effective {(td - timedelta(days=200)).isoformat()} to {(td + timedelta(days=165)).isoformat()}.

## 3. Services
General business consultancy services as requested by the Client from time to time. No deliverables or reports are specified.

## 4. Fees
A flat fee of USD {n0(amount)} per milestone, payable on the Consultant's request. Invoices are not required.

## 5. Payment
By wire to the Consultant's account {cp.acct}, {cp.country}.
{FOOT}"""
    docs["edd_jurisdiction_list_2026.md"] = f"""# Enhanced Due Diligence Jurisdiction List (internal, v2026.2)

_Synthetic internal policy document for prototype testing; not an official designation of any country._

## 1. Listed Jurisdictions
{table(["Code", "Jurisdiction", "Reason"], [["MH", "Marshall Islands", "Limited beneficial-ownership transparency (internal assessment)"], ["VG", "British Virgin Islands", "Frequent use of nominee structures (internal assessment)"]])}

## 2. Required Controls
Payments to listed jurisdictions require a documented commercial rationale, an invoice and evidence of delivery. Payments without these are escalated to a human reviewer.
{FOOT}"""
    twin = make_twin(cp, "Advisors", cc="GB"); d_fn = f"contract_{twin.slug}.md"
    docs[d_fn] = f"""# Consultancy Agreement: {make_external(None, 'US', noun='Retail').name} / {twin.name}

_{twin.name} is a different company from {cp.name}._

## 1. Services
Market-entry study with three defined deliverables; fee USD {n0(amount)} against invoice and accepted report.
{FOOT}"""
    tx = mk_txn(cust, cp, amount, "USD", stamp(td), "SWIFT", "Consultancy milestone payment", "HIGH_RISK_JURISDICTION")
    emit("high_risk_jurisdiction", "suspicious", tx, docs, "Medium", "sufficient", True, [f"contract_{cp.slug}.md", "edd_jurisdiction_list_2026.md", fn_kyc(cust)], [d_fn],
         ["high_risk_jurisdiction", "no_supporting_docs"],
         f"USD {n0(amount)} to an entity in a jurisdiction on the bank's internal EDD list under a vague contract with no deliverables and no invoice requirement. Distractor: well-specified contract of a similarly named UK firm.")


# --------------------------------------------------------------------------- #
# INSUFFICIENT / CONFLICTING-EVIDENCE archetypes (the system should abstain and escalate)
# --------------------------------------------------------------------------- #
from dataclasses import replace  # noqa: E402


def a_expired_contract():
    """INSUFFICIENT EVIDENCE. The only contract expired months ago (no auto-renewal) and was signed by a CEO
    who has since resigned; the KYC is overdue and still names the former CEO. The business is plausible, but the current
    basis and signing authority cannot be confirmed. Expected: Medium / insufficient / review (outdated_information).
    Distractor: a still-valid contract of a similarly named supplier.
    """
    ik = R.choice(list(INDUSTRIES)); ind = INDUSTRIES[ik]; cust = make_customer(ik); cp = make_external(ik, R.choice(LEGIT_EXT)); ccy = cp.ccy
    td = rand_date(); expired = td - timedelta(days=R.randint(150, 500)); start = expired - timedelta(days=730)
    chg = td - timedelta(days=R.randint(120, 260)); old_ceo, new_ceo = person(), cust.ceo
    cap = R.randint(8, 20) * 10_000; amount = int(round(cap * R.uniform(0.5, 0.95), -3))
    cust.ceo = old_ceo  # the KYC on file still names the former CEO
    kyc = kyc_doc(cust, [f"Outgoing: supplier payments typically up to {ccy} {n0(cap)} per payment."], review=f"2024-{R.randint(1, 9):02d}-1{R.randint(0, 9)}")
    cust.ceo = new_ceo
    docs = {fn_kyc(cust): kyc,
            fn_reg(cust): registration_doc(cust, officers=[[new_ceo, "Director and CEO", chg.isoformat()], [cust.board[1], "Director", add_months(cust.inc, 30).isoformat()]],
                                           changes=[(cust.inc.isoformat(), "Company incorporated"), (chg.isoformat(), f"{old_ceo} resigned as director and CEO"), (chg.isoformat(), f"{new_ceo} appointed as director and CEO")]),
            f"contract_{cp.slug}.md": supply_contract(cust, cp, ind["goods"], start, expired, cap, ccy, "calendar quarter", signer_c=old_ceo)}
    d_fn, d_txt = distractor_supply(cp, ik, cap, start, td + timedelta(days=400)); docs[d_fn] = d_txt
    tx = mk_txn(cust, cp, amount, ccy, stamp(td), "SWIFT", f"{ind['goods']} supply {date(td.year, 1, 1).year}/{td.year + 1}", "HV_CROSS_BORDER")
    emit("expired_contract", "insufficient", tx, docs, "Medium", "insufficient", True, [f"contract_{cp.slug}.md", fn_reg(cust), fn_kyc(cust)], [d_fn], ["outdated_information"],
         f"Only contract expired {expired} (no auto-renewal) and was signed by {old_ceo}, who resigned {chg}; KYC is overdue and still names the former CEO. Business is plausible but current terms and signing authority cannot be confirmed. Distractor: valid contract of a similarly named supplier.")


def a_conflicting_bank():
    """CONFLICTING EVIDENCE. Supplier and amount fit the contract, but the invoice moves payment from the contract's
    bank account to an account in another country without the signed change notice the contract requires (invoice-redirection
    pattern). Expected: Medium / conflicting / review (counterparty_mismatch).
    Distractor: an unrelated invoice that uses the same new account.
    """
    ik = R.choice(list(INDUSTRIES)); ind = INDUSTRIES[ik]; cust = make_customer(ik); cp = make_external(ik, R.choice(LEGIT_EXT)); ccy = cp.ccy
    td = rand_date(); start = td - timedelta(days=R.randint(200, 600)); end = td + timedelta(days=R.randint(200, 600))
    cap = R.randint(10, 25) * 10_000; amount = int(round(cap * R.uniform(0.5, 0.9), -3)); cc2 = R.choice([c for c in OFFSHORE + ["CY", "PA"] if c in COUNTRY and c != cp.cc])
    new_acct = f"ACCT-EXT-{cc2}-{R.randint(1000, 9999)}"; cp_new = replace(cp, acct=new_acct, cc=cc2)
    invno = f"INV-{cp.word[:3].upper()}-{R.randint(1000, 9999)}"; inv_fn = f"invoice_{cp.slug}_{invno.lower()}.md"
    docs = base_docs(cust, [f"Outgoing: supplier payments to approved suppliers, including {cp.name} ({cp.country}).",
                            "Payments are made only to the bank account recorded in the supplier contract."])
    docs[f"contract_{cp.slug}.md"] = supply_contract(cust, cp, ind["goods"], start, end, cap, ccy, "order",
                                                     bank_note="Any change of bank details must be confirmed by a signed notice from the Seller's authorised signatory.")
    docs[inv_fn] = invoice_doc(cp, cust, invno, td - timedelta(days=10), [(ind["goods"].capitalize(), amount)], ccy, acct=new_acct, acct_country=COUNTRY[cc2],
                               extra="Note: our bank details have changed. No signed change notice is attached.")
    twin = make_twin(cp, "Supplies", cc=R.choice([c for c in LEGIT_EXT if c != cp.cc])); d_fn = f"invoice_{twin.slug}_inv_{R.randint(1000, 9999)}.md"
    docs[d_fn] = invoice_doc(twin, make_external(ik, "US", noun="Retail"), f"INV-{R.randint(1000, 9999)}", td - timedelta(days=20), [("Industrial goods", amount)], twin.ccy,
                             acct=new_acct, acct_country=COUNTRY[cc2], extra=f"_{twin.name} is a different company from {cp.name}._")
    tx = mk_txn(cust, cp_new, amount, ccy, stamp(td), "SWIFT", f"Invoice {invno}", "BENEFICIARY_ACCOUNT_CHANGE")
    emit("conflicting_bank", "insufficient", tx, docs, "Medium", "conflicting", True, [f"contract_{cp.slug}.md", inv_fn, fn_kyc(cust)], [d_fn], ["counterparty_mismatch"],
         f"Supplier and amount fit the contract, but the invoice redirects payment from the contract's {cp.country} account to a {COUNTRY[cc2]} account without the signed change notice the contract requires (possible invoice redirection). Distractor: unrelated invoice using the same new account.")


def a_lapsed_grant():
    """INSUFFICIENT EVIDENCE. A non-profit receives a grant larger than anything in its profile; the only grant
    agreement on file covers an earlier year and has expired. Expected: Medium / insufficient / review (outdated_information).
    Distractor: a 2026 grant for exactly the same amount, but to a different organisation.
    """
    cust = make_customer(None, "US", noun="Education Foundation", desc="is a registered non-profit that funds rural school programmes", revenue=R.randint(2, 6) * 1_000_000)
    donor = make_external(None, R.choice(["SE", "NL", "DE"]), noun="Philanthropic Fund"); ccy = donor.ccy
    td = rand_date(); old_amt = R.randint(5, 12) * 10_000; amount = old_amt * R.choice([2, 2, 3]); yr = R.choice([2022, 2023, 2024])
    docs = {fn_kyc(cust): kyc_doc(cust, ["Donations and grants typically between USD 20,000 and USD 120,000 per payment, mostly from domestic donors.", "Large international grants are not part of the usual profile."], review="2025-01-20"),
            fn_reg(cust): registration_doc(cust, activity="Charitable education programmes"),
            f"grant_agreement_{donor.slug}_{cust.slug}.md": f"""# Grant Agreement: {donor.name} / {cust.name}

## 1. Parties
{donor.name}, {donor.country} (the "Donor") and {cust.name} (the "Recipient").

## 2. Grant Amount and Period
The Donor grants {ccy} {n0(old_amt)} for programme year {yr}. The grant period ended on {yr}-12-31.

## 3. Renewal
Any further or increased grant requires a new written grant agreement. This agreement creates no obligation beyond the {yr} grant period.
{FOOT}"""}
    twin = make_twin(cust, "Youth Sports Fund", customer=True, desc="funds youth sports programmes"); d_fn = f"grant_agreement_{donor.slug}_{twin.slug}.md"
    docs[d_fn] = f"""# Grant Agreement: {donor.name} / {twin.name}

_{twin.name} is a different organisation from {cust.name}._

## 1. Grant Amount and Period
The Donor grants {ccy} {n0(amount)} for programme year 2026, valid 2026-01-01 to 2026-12-31.
{FOOT}"""
    tx = mk_txn(donor, cust, amount, ccy, stamp(td), "SWIFT", "Programme grant 2026", "LARGE_INTERNATIONAL_DONATION")
    emit("lapsed_grant", "insufficient", tx, docs, "Medium", "insufficient", True, [f"grant_agreement_{donor.slug}_{cust.slug}.md", fn_kyc(cust)], [d_fn], ["outdated_information"],
         f"Only grant on file is {ccy} {n0(old_amt)} for {yr} and has expired; {ccy} {n0(amount)} exceeds the KYC range. Distractor grants exactly {ccy} {n0(amount)} for 2026 but to a different organisation.")


def a_lapsed_lease():
    """INSUFFICIENT EVIDENCE. Routine monthly rent equals the lease amount, but the only lease on file has expired
    and no extension exists. Expected: Medium / insufficient / review (outdated_information).
    Distractor: a current lease of another unit of the same landlord.
    """
    ik = R.choice(["printing", "furniture", "medical", "food"]); cust = make_customer(ik); landlord = make_external(None, "US", noun="Properties"); td = rand_date()
    rent = R.randint(18, 45) * 1000; end = td - timedelta(days=R.randint(45, 120)); start = end - timedelta(days=365 * 3)
    docs = base_docs(cust, [f"Outgoing: monthly rent of about USD {n0(rent)} to the landlord, supplier payments and payroll."])
    docs[f"lease_agreement_{landlord.slug}_{cust.slug}.md"] = f"""# Commercial Lease Agreement: {landlord.name} / {cust.name}

## 1. Parties and Premises
{landlord.name} (the "Landlord") leases Unit 4B, {landlord.city} Business Park, to {cust.name} (the "Tenant").

## 2. Term
Fixed term from {start.isoformat()} to {end.isoformat()}. Renewal requires a written lease extension signed by both parties.

## 3. Rent
Monthly rent USD {n0(rent)}, payable on the first day of each month to account {landlord.acct}.
{FOOT}"""
    d_fn = f"lease_agreement_{landlord.slug}_unit_7a.md"
    docs[d_fn] = f"""# Commercial Lease Agreement: {landlord.name} / {person()}

_A different tenant and a different unit (Unit 7A) of the same landlord._

## 1. Term
Fixed term {(td - timedelta(days=200)).isoformat()} to {(td + timedelta(days=900)).isoformat()}. Monthly rent USD {n0(rent)}.
{FOOT}"""
    tx = mk_txn(cust, landlord, rent, "USD", stamp(td), "ACH", f"Rent {td:%B %Y} Unit 4B", "NEW_BENEFICIARY_90D")
    emit("lapsed_lease", "insufficient", tx, docs, "Medium", "insufficient", True, [f"lease_agreement_{landlord.slug}_{cust.slug}.md", fn_kyc(cust)], [d_fn], ["outdated_information"],
         f"Rent equals the lease amount, but the only lease on file expired {end} with no extension on file, so the current basis for payment cannot be confirmed. Distractor: current lease of another unit with the same rent.")


def a_stale_kyc():
    """INSUFFICIENT EVIDENCE. Payment matches a valid contract and invoice, but the KYC review is about two years old and the
    registry shows ownership and director changes since then; no current beneficial-ownership declaration exists.
    Expected: Medium / insufficient / review (outdated_information). Distractor: verified structure of a similarly named company.
    """
    ik = R.choice(list(INDUSTRIES)); ind = INDUSTRIES[ik]; cust = make_customer(ik); cp = make_external(ik, R.choice(LEGIT_EXT)); ccy = cp.ccy; td = rand_date()
    cap = R.randint(10, 30) * 10_000; amount = int(round(cap * R.uniform(0.5, 0.9), -3)); invno = f"INV-{cp.word[:3].upper()}-{R.randint(1000, 9999)}"; inv_fn = f"invoice_{cp.slug}_{invno.lower()}.md"
    cust.owners = [(person(), 60), (person(), 40)]; a, b = cust.owners; c = person(); chg1, chg2 = date(2025, 3, 18), date(2026, 1, 22)
    docs = {fn_kyc(cust): kyc_doc(cust, [f"Outgoing: supplier payments typically up to {ccy} {n0(cap)} per payment."], review=f"2023-02-{R.randint(10, 25)}"),
            fn_reg(cust): registration_doc(cust, changes=[(cust.inc.isoformat(), "Company incorporated"), (chg1.isoformat(), f"60% of shares transferred from {a[0]} to {c}"),
                                                          (chg2.isoformat(), "New director appointed")]),
            f"contract_{cp.slug}.md": supply_contract(cust, cp, ind["goods"], td - timedelta(days=500), td + timedelta(days=500), cap, ccy, "calendar quarter"),
            inv_fn: invoice_doc(cp, cust, invno, td - timedelta(days=11), [(ind["goods"].capitalize(), amount)], ccy)}
    twin = make_twin(cust, "Group", customer=True); d_fn = fn_struct(twin)
    docs[d_fn] = structure_doc(twin, notes=[f"_{twin.name} is a different company from {cust.name}._", "Beneficial ownership verified in 2026."])
    tx = mk_txn(cust, cp, amount, ccy, stamp(td), "SWIFT", f"Invoice {invno}", "HV_CROSS_BORDER")
    emit("stale_kyc", "insufficient", tx, docs, "Medium", "insufficient", True, [fn_kyc(cust), fn_reg(cust), f"contract_{cp.slug}.md", inv_fn], [d_fn], ["outdated_information"],
         f"The payment matches a valid contract and invoice, but the KYC review is about 2 years old and the registry shows ownership and director changes since; no current beneficial-ownership declaration exists. Distractor: verified structure of a similarly named company.")


def a_registry_conflict(variant: str):
    """CONFLICTING EVIDENCE. Contract and amount look normal, but the registry contradicts the counterparty.
    `struck_off`: the registry says the supplier was dissolved before it issued the invoice.
    `renamed`: the invoice quotes a registration number that does not match the registry.
    Expected: Medium / conflicting / review (counterparty_mismatch). Distractor: registry extract of a similarly named, active company.
    """
    ik = R.choice(list(INDUSTRIES)); ind = INDUSTRIES[ik]; cust = make_customer(ik); cp = make_external(ik, R.choice(LEGIT_EXT)); ccy = cp.ccy; td = rand_date()
    cap = R.randint(10, 30) * 10_000; amount = int(round(cap * R.uniform(0.5, 0.9), -3)); invno = f"INV-{cp.word[:3].upper()}-{R.randint(1000, 9999)}"; inv_fn = f"invoice_{cp.slug}_{invno.lower()}.md"
    docs = base_docs(cust, [f"Outgoing: supplier payments to approved suppliers, including {cp.name} ({cp.country})."])
    docs[f"contract_{cp.slug}.md"] = supply_contract(cust, cp, ind["goods"], td - timedelta(days=400), td + timedelta(days=400), cap, ccy, "calendar quarter")
    if variant == "struck_off":
        gone = date(2026, R.randint(1, 4), R.randint(1, 28))
        docs[fn_reg(cp)] = registration_doc(cp, status=f"Struck off and dissolved on {gone.isoformat()}", changes=[(cp.inc.isoformat(), "Company incorporated"), (gone.isoformat(), "Struck off the register and dissolved")],
                                            notes=["The company no longer exists as a legal entity."])
        docs[inv_fn] = invoice_doc(cp, cust, invno, td - timedelta(days=10), [(ind["goods"].capitalize(), amount)], ccy)
        why = f"the registry shows {cp.name} was struck off and dissolved on {gone}, yet it issued an invoice in {td:%B %Y}"
    else:
        wrong = f"{cp.cc}-{R.randint(1000000, 9999999)}"
        docs[fn_reg(cp)] = registration_doc(cp)
        docs[inv_fn] = invoice_doc(cp, cust, invno, td - timedelta(days=10), [(ind["goods"].capitalize(), amount)], ccy, reg_no=wrong)
        why = f"the invoice quotes registration number {wrong}, which does not match the registry ({cp.reg_no})"
    twin = make_twin(cp, "Trading", cc=R.choice([c for c in LEGIT_EXT if c != cp.cc])); d_fn = fn_reg(twin)
    docs[d_fn] = registration_doc(twin, notes=[f"_{twin.name} is a different company from {cp.name}._", "Active; no changes recorded."])
    tx = mk_txn(cust, cp, amount, ccy, stamp(td), "SWIFT", f"Invoice {invno}", "HV_CROSS_BORDER")
    emit("registry_conflict", "insufficient", tx, docs, "Medium", "conflicting", True, [f"contract_{cp.slug}.md", inv_fn, fn_reg(cp), fn_kyc(cust)], [d_fn], ["counterparty_mismatch"],
         f"Contract and amount look normal, but {why}. Evidence conflicts. Distractor: active registry of a similarly named company.")


def a_poa_expired():
    """INSUFFICIENT EVIDENCE. A payment is instructed by an attorney-in-fact whose power of attorney lapsed months ago;
    no renewal is on file. Expected: Medium / insufficient / review (outdated_information).
    Distractor: a valid power of attorney by the same agent for a similarly named company.
    """
    ik = R.choice(list(INDUSTRIES)); cust = make_customer(ik); cp = make_external(ik, R.choice(LEGIT_EXT)); ccy = cp.ccy; td = rand_date(); agent = person()
    limit = R.randint(10, 30) * 10_000; amount = int(round(limit * R.uniform(0.4, 0.9), -3)); expiry = date(2026, 6, 30)
    docs = base_docs(cust, ["Account instructions are accepted only from signatories on the mandate. Agents must hold a current power of attorney on file."])
    docs[f"power_of_attorney_{cust.slug}.md"] = f"""# Power of Attorney: {cust.name}

## 1. Grant
{cust.name} appoints {agent} as attorney-in-fact to instruct payments from account {cust.acct}, up to {ccy} {n0(limit)} per payment.

## 2. Term
This power of attorney is valid from {add_months(expiry, -12).isoformat()} until {expiry.isoformat()} and lapses automatically on that date unless renewed in writing.

## 3. Signatories
Granted by {cust.ceo}, CEO.
{FOOT}"""
    twin = make_twin(cust, "Imports", customer=True); d_fn = f"power_of_attorney_{twin.slug}.md"
    docs[d_fn] = f"""# Power of Attorney: {twin.name}

_{twin.name} is a different company from {cust.name}; the same agent acts for both._

## 1. Term
{agent} may instruct payments up to {ccy} {n0(limit)} per payment, valid until 2027-06-30.
{FOOT}"""
    tx = mk_txn(cust, cp, amount, ccy, stamp(td), "SWIFT", f"Equipment purchase, instructed by attorney-in-fact {agent}", "AGENT_INSTRUCTED_PAYMENT")
    emit("poa_expired", "insufficient", tx, docs, "Medium", "insufficient", True, [f"power_of_attorney_{cust.slug}.md", fn_kyc(cust)], [d_fn], ["outdated_information"],
         f"Payment instructed by {agent} in {td:%B %Y}, but the only power of attorney on file lapsed on {expiry}; no renewal or board mandate is on file. Distractor: a valid power of attorney by the same agent for a similarly named company.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
N_GENERATED = 40
# (pattern label, builder). The multiplier is how many cases of that pattern are generated.
PLAN = ([("supplier_goods", lambda: a_supplier(False))] * 3 + [("supplier_services", lambda: a_supplier(True))] * 2          # legit 12
        + [("dividend", a_dividend)] * 2 + [("loan_drawdown", a_loan)] * 2
        + [("proceeds_share", lambda: a_proceeds("share")), ("proceeds_inherit", lambda: a_proceeds("inherit")),
           ("proceeds_insurance", lambda: a_proceeds("insurance"))]
        + [("structuring", a_structuring)] * 2 + [("profile_mismatch", a_profile_mismatch)] * 2                              # suspicious 16
        + [("shell_beneficiary", a_shell)] * 2 + [("over_contract", lambda: a_over_contract(False))] * 2
        + [("over_contract_severe", lambda: a_over_contract(True))] + [("pass_through", a_pass_through)] * 2
        + [("related_party", a_related_party)] * 2 + [("ubo_change", a_ubo_change)] * 2 + [("high_risk_jurisdiction", a_high_risk)]
        + [("expired_contract", a_expired_contract)] * 2 + [("conflicting_bank", a_conflicting_bank)] * 2                    # insufficient 12
        + [("lapsed_grant", a_lapsed_grant), ("lapsed_lease", a_lapsed_lease)] + [("stale_kyc", a_stale_kyc)] * 2
        + [("registry_conflict", lambda: a_registry_conflict("struck_off")), ("registry_conflict", lambda: a_registry_conflict("renamed"))]
        + [("poa_expired", a_poa_expired)] * 2)

# Scenario pattern of the hand-written seed cases (only used for the case table).
HAND_WRITTEN_PATTERNS = {1: "supplier_services", 2: "supplier_goods", 3: "proceeds_property", 4: "structuring", 5: "profile_mismatch",
                         6: "shell_beneficiary", 7: "over_contract", 8: "expired_contract", 9: "conflicting_bank", 10: "lapsed_grant"}


def main() -> int:
    """Generate the cases, write all files, merge the golden labels with the hand-written ones and print statistics."""
    from collections import Counter

    from src.schemas import GoldenCaseSet, TransactionAlert  # validate against the real data contract

    assert len(PLAN) == N_GENERATED, len(PLAN)
    golden_path = EVAL_DIR / "golden_cases.json"

    # 1) Keep the hand-written seed cases (CASE-01..CASE-10) exactly as they are in eval/golden_cases.json.
    hand_written = [c for c in json.loads(golden_path.read_text(encoding="utf-8"))["cases"] if int(c["case_id"].split("-")[1]) < FIRST_CASE]
    assert len(hand_written) == FIRST_CASE - 1, "eval/golden_cases.json must contain the hand-written CASE-01..CASE-10"
    seed_docs = {f for c in hand_written for f in c["expected_reference_files"] + c["forbidden_files"]}

    # 2) Generate the new cases (the shuffle interleaves scenario types so case numbers carry no information).
    R.shuffle(PLAN)
    for _, builder in PLAN:
        builder()
    assert not seed_docs & set(DOCSET), "a generated document collides with a hand-written one"
    tx_ids = [c["transaction"]["transaction_id"] for c in CASES]
    assert len(tx_ids) == len(set(tx_ids)), "duplicate transaction ids"

    # 3) Remove outputs of any previous run so renamed or dropped entities never leave stale files behind.
    DOCS_DIR.mkdir(parents=True, exist_ok=True); TXN_DIR.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "data" / "generated_docs_manifest.txt"
    if manifest.exists():
        for old_name in manifest.read_text(encoding="utf-8").split():
            (DOCS_DIR / old_name).unlink(missing_ok=True)
    for old_txn in TXN_DIR.glob("CASE-*.json"):
        if int(old_txn.name[5:7]) >= FIRST_CASE:
            old_txn.unlink()
    manifest.write_text("\n".join(sorted(DOCSET)) + "\n", encoding="utf-8")

    # 4) Write documents and transactions; validate every alert against the Pydantic contract.
    for name, text in DOCSET.items():
        (DOCS_DIR / name).write_text(text, encoding="utf-8")
    generated = []
    for c in CASES:
        entry = {k: v for k, v in c.items() if k != "arch"}  # "arch" is only for the case table
        TransactionAlert.model_validate(entry["transaction"])
        tx_file = TXN_DIR / f"{c['case_id']}_{c['transaction']['transaction_id']}.json"
        tx_file.write_text(json.dumps(entry["transaction"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        generated.append(entry)

    # 5) One golden file for all 50 cases.
    all_cases = hand_written + generated
    payload = {"schema_version": "0.1.0", "cases": all_cases}
    GoldenCaseSet.model_validate(payload)
    golden_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 6) Human-readable case table.
    patterns = {c["case_id"]: c["arch"] for c in CASES}
    rows = []
    for c in all_cases:
        number = int(c["case_id"].split("-")[1])
        pattern = patterns.get(c["case_id"]) or HAND_WRITTEN_PATTERNS[number] + " (hand-written)"
        rows.append(f"| {c['case_id']} | {pattern} | {c['category']} | {c['expected_risk_level']} | {c['expected_evidence_status']} | "
                    f"{'Yes' if c['expected_needs_human_review'] else 'No'} | {c['notes']} |")
    (ROOT / "data" / "cases.md").write_text(
        "# All 50 Cases\n\nGround truth: `eval/golden_cases.json`. CASE-01 to CASE-10 are hand-written; CASE-11 to CASE-50 are generated by "
        "`scripts/generate_synthetic_data.py` (fixed seed).\n\n| Case | Pattern | Category | Risk | Evidence | Human review | Scenario |\n"
        "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n", encoding="utf-8")

    n_docs = len(list(DOCS_DIR.iterdir()))
    print(f"cases: {len(all_cases)} ({len(hand_written)} hand-written + {len(generated)} generated) | documents on disk: {n_docs}")
    print("by category:", dict(Counter(c["category"] for c in all_cases)))
    print("by risk:", dict(Counter(c["expected_risk_level"] for c in all_cases)),
          "| by evidence:", dict(Counter(c["expected_evidence_status"] for c in all_cases)))
    return 0

if __name__ == "__main__":
    sys.exit(main())
