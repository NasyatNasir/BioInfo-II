"""Unit tests for the assignment-facing functions in assignment1.py."""

import json
import math

import pandas as pd
import pytest

import assignment1


def sample_string_rows():
    return [
        {
            "stringId_A": "9606.seed",
            "stringId_B": "9606.partner1",
            "preferredName_A": "PCNA",
            "preferredName_B": "GENE1",
            "score": 0.95,
        },
        {
            "stringId_A": "9606.seed",
            "stringId_B": "9606.partner2",
            "preferredName_A": "PCNA",
            "preferredName_B": "GENE2",
            "score": 0.70,
        },
        {
            "stringId_A": "9606.seed",
            "stringId_B": "9606.partner3",
            "preferredName_A": "PCNA",
            "preferredName_B": "GENE3",
            "score": 0.69,
        },
    ]


def test_retrieve_ppi_string_rejects_blank_target():
    with pytest.raises(ValueError, match="must not be empty"):
        assignment1.retrieve_ppi_string("   ")


def test_retrieve_ppi_string_requests_human_high_confidence_and_caches(
    tmp_path, monkeypatch
):
    rows = sample_string_rows()
    monkeypatch.setattr(assignment1, "STRING_CACHE_DIR", tmp_path)
    monkeypatch.setattr(assignment1, "_wait_between_string_requests", lambda: None)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return rows

    captured = {}

    def fake_get(url, params, timeout):
        captured.update(url=url, params=params, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr(assignment1.requests, "get", fake_get)
    result = assignment1.retrieve_ppi_string(" pcna ")

    assert list(result["preferredName_B"]) == ["GENE1", "GENE2"]
    assert list(result["score"]) == [0.95, 0.70]
    assert captured["params"]["identifiers"] == "PCNA"
    assert captured["params"]["species"] == 9606
    assert captured["params"]["required_score"] == 700
    assert captured["params"]["limit"] > 20

    cache_path = tmp_path / "PCNA_interaction_partners.json"
    saved = json.loads(cache_path.read_text(encoding="utf-8"))
    assert saved["retrieved_on"]
    assert saved["response"] == rows


def test_retrieve_ppi_string_uses_cache_without_network(tmp_path, monkeypatch):
    rows = sample_string_rows()
    monkeypatch.setattr(assignment1, "STRING_CACHE_DIR", tmp_path)
    (tmp_path / "PCNA_interaction_partners.json").write_text(
        json.dumps({"retrieved_on": "2026-12-09", "response": rows}),
        encoding="utf-8",
    )

    def unexpected_request(*args, **kwargs):
        pytest.fail("cached retrieval should not make a network request")

    monkeypatch.setattr(assignment1.requests, "get", unexpected_request)
    result = assignment1.retrieve_ppi_string("PCNA")
    assert list(result["preferredName_B"]) == ["GENE1", "GENE2"]


def test_retrieve_ppi_string_rejects_unexpected_response(tmp_path, monkeypatch):
    monkeypatch.setattr(assignment1, "STRING_CACHE_DIR", tmp_path)
    monkeypatch.setattr(assignment1, "_wait_between_string_requests", lambda: None)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"error": "unexpected"}

    monkeypatch.setattr(assignment1.requests, "get", lambda *a, **k: FakeResponse())
    with pytest.raises(ValueError, match="expected a list"):
        assignment1.retrieve_ppi_string("PCNA")


def test_build_msa_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one sequence"):
        assignment1.build_msa({})


def test_build_msa_rejects_pre_gapped_raw_sequence():
    with pytest.raises(ValueError, match="already contains alignment gaps"):
        assignment1.build_msa({"human": "AC-G"})


def test_build_msa_aligns_sequences_and_preserves_residues():
    sequences = {"human": "ACGT", "mouse": "ACGT", "rat": "AGT"}
    alignment = assignment1.build_msa(sequences)

    assert set(alignment) == set(sequences)
    assert len({len(sequence) for sequence in alignment.values()}) == 1
    assert {name: sequence.replace("-", "") for name, sequence in alignment.items()} == sequences
    assert alignment["human"] == "ACGT"
    assert alignment["mouse"] == "ACGT"


def test_build_msa_handles_one_sequence():
    assert assignment1.build_msa({"human": "ACGT"}) == {"human": "ACGT"}


def test_sp_score_rejects_unequal_alignment_lengths():
    with pytest.raises(ValueError, match="same length"):
        assignment1.sp_score(["AA", "A"])


def test_sp_score_matches_assignment_example():
    alignment = ["GA-TT", "GACTT", "GA-TA"]
    assert assignment1.sp_score(alignment) == 14


def test_sp_score_returns_zero_for_one_sequence():
    assert assignment1.sp_score(["ACGT-"]) == 0


def test_column_entropy_rejects_non_string_input():
    with pytest.raises(TypeError):
        assignment1.column_entropy(None)


def test_column_entropy_matches_assignment_example():
    assert assignment1.column_entropy("KKVE") == pytest.approx(1.5)


def test_column_entropy_ignores_gaps_and_handles_all_gap_column():
    assert assignment1.column_entropy("K-K-") == pytest.approx(0.0)
    assert assignment1.column_entropy("---") == 0.0


def test_conservation_score_rejects_unequal_alignment_lengths():
    with pytest.raises(ValueError, match="same length"):
        assignment1.conservation_score(["AA", "A"])


def test_conservation_score_uses_only_columns_at_or_below_half_gaps():
    alignment = ["KA-", "KV-", "K--", "K--"]
    # First column entropy is 0; second is 1 bit. The 75%-gap third column
    # is excluded, leaving mean(log2(20) - 0, log2(20) - 1).
    expected = math.log2(20) - 0.5
    assert assignment1.conservation_score(alignment) == pytest.approx(expected)


def test_conservation_score_returns_nan_when_no_column_passes_gap_limit():
    assert math.isnan(assignment1.conservation_score(["-", "-", "A"]))


def test_analyze_families_rejects_invalid_input_type():
    with pytest.raises(TypeError, match="families must map"):
        assignment1.analyze_families(["not", "a", "mapping"])


def test_analyze_families_returns_alignment_and_metrics():
    result = assignment1.analyze_families(
        {"PCNA": {"human": "AA", "mouse": "AA"}}
    )

    assert result["PCNA"]["alignment"] == {"human": "AA", "mouse": "AA"}
    assert result["PCNA"]["sum_of_pairs_score"] == 4
    assert result["PCNA"]["column_entropies"] == [0.0, 0.0]
    assert result["PCNA"]["conservation_score"] == pytest.approx(math.log2(20))


def test_analyze_families_accepts_no_families():
    assert assignment1.analyze_families({}) == {}


def test_generate_network_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        assignment1.generate_network([])


def test_generate_network_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        assignment1.generate_network(pd.DataFrame({"score": [0.9]}))


def test_generate_network_rejects_invalid_score():
    interactions = pd.DataFrame(
        {"preferredName_A": ["A"], "preferredName_B": ["B"], "score": [1.2]}
    )
    with pytest.raises(ValueError, match="from 0 to 1"):
        assignment1.generate_network(interactions)


def test_generate_network_builds_weighted_edges_and_applies_cutoff():
    interactions = pd.DataFrame(
        {
            "preferredName_A": ["A", "B", "A"],
            "preferredName_B": ["B", "C", "C"],
            "score": [0.9, 0.7, 0.69],
        }
    )
    graph = assignment1.generate_network(interactions)

    assert set(graph.nodes) == {"A", "B", "C"}
    assert set(graph.edges) == {("A", "B"), ("B", "C")}
    assert graph["A"]["B"]["weight"] == pytest.approx(0.9)
    assert graph["A"]["B"]["distance"] == pytest.approx(1 / 0.9)
    assert graph["B"]["C"]["weight"] == pytest.approx(0.7)


def test_generate_network_rejects_missing_protein_names():
    interactions = pd.DataFrame(
        {"preferredName_A": ["A"], "preferredName_B": [None], "score": [0.9]}
    )
    with pytest.raises(ValueError, match="cannot be missing"):
        assignment1.generate_network(interactions)


def test_get_centralities_rejects_non_graph():
    with pytest.raises(TypeError, match="NetworkX graph"):
        assignment1.get_centralities("not a graph")


def test_get_centralities_handles_empty_graph():
    result = assignment1.get_centralities(assignment1.nx.Graph())
    assert list(result.columns) == [
        "degree", "betweenness", "closeness", "eigenvector", "pagerank"
    ]
    assert result.empty


def test_get_centralities_returns_expected_values_for_triangle():
    graph = assignment1.nx.complete_graph(["A", "B", "C"])
    for protein_a, protein_b in graph.edges:
        graph[protein_a][protein_b]["weight"] = 0.8
        graph[protein_a][protein_b]["distance"] = 1 / 0.8

    result = assignment1.get_centralities(graph)

    assert set(result.index) == {"A", "B", "C"}
    assert list(result.columns) == [
        "degree", "betweenness", "closeness", "eigenvector", "pagerank"
    ]
    assert all(value == pytest.approx(1.0) for value in result["degree"])
    assert all(value == pytest.approx(0.0) for value in result["betweenness"])
    assert all(value == pytest.approx(0.8) for value in result["closeness"])
    assert all(
        value == pytest.approx(1 / math.sqrt(3)) for value in result["eigenvector"]
    )
    assert all(value == pytest.approx(1 / 3) for value in result["pagerank"])
