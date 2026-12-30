import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cost import CallEstimate  # noqa: E402
from s1_ingest_chunk import bucket_for, classify_page  # noqa: E402


def test_mix_b_projection_under_cap():
    t1 = CallEstimate("gemini-4-hydrogen", "MEDIUM", 2800, 2000, 2500).cost()
    t2 = CallEstimate("gemini-3.8-flash", "LOW", 2800, 2000, 1000).cost()
    total = 400 * t1 + 1000 * t2 + 600 * t2
    assert 15 < total < 19, total


def test_buckets():
    assert bucket_for("WHO Guidelines for Malaria.pdf") == "malaria"
    assert bucket_for("imci-chart-booklet.pdf") == "mnch_imci"
    assert bucket_for("Noncommunicable Disease.pdf") == "ncd_pen"
    assert bucket_for("WHO recommendations on maternal health.pdf") == "mnch_imci"


def test_page_filters():
    refs = "References\n" + "\n".join(f"Smith J et al. Trial. Lancet (2019); doi:10.1/{i}" for i in range(15))
    assert classify_page(refs, 300, 400) == (False, "references")
    clinical = ("Assess the child for general danger signs. If the child is not able to drink or breastfeed, "
                "refer urgently to hospital. Give ORS and zinc for diarrhoea. Counsel the mother on when to "
                "return immediately. Check for fever and malaria with an RDT. ") * 2
    assert classify_page(clinical, 50, 400)[0] is True
    assert classify_page("tiny", 5, 400) == (False, "near_empty")

