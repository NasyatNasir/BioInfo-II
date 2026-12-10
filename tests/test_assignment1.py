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


def test_load_assignment_data_reports_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="PCNA_interactions.csv"):
        assignment1.load_assignment_data(tmp_path)


def test_load_assignment_data_rejects_incomplete_interaction_table(tmp_path):
    (tmp_path / "PCNA_interactions.csv").write_text("gene,score\nA,0.9\n", encoding="utf-8")
    (tmp_path / "PCNA_families.json").write_text('{"PCNA": {"human": "AA"}}', encoding="utf-8")

    with pytest.raises(ValueError, match="interaction CSV is missing"):
        assignment1.load_assignment_data(tmp_path)


def test_load_assignment_data_loads_valid_pcna_files(tmp_path):
    (tmp_path / "PCNA_interactions.csv").write_text(
        "preferredName_A,preferredName_B,score\nPCNA,GENE1,0.9\n", encoding="utf-8"
    )
    (tmp_path / "PCNA_families.json").write_text(
        '{"PCNA": {"human": "AA", "mouse": "AA"}}', encoding="utf-8"
    )

    interactions, families = assignment1.load_assignment_data(tmp_path)

    assert list(interactions.columns) == ["preferredName_A", "preferredName_B", "score"]
    assert interactions.loc[0, "score"] == pytest.approx(0.9)
    assert families == {"PCNA": {"human": "AA", "mouse": "AA"}}


def test_load_assignment_data_uses_user_selected_seed(tmp_path):
    (tmp_path / "SOD1_interactions.csv").write_text(
        "preferredName_A,preferredName_B,score\nSOD1,GENE1,0.9\n", encoding="utf-8"
    )
    (tmp_path / "SOD1_families.json").write_text(
        '{"SOD1": {"human": "AA", "mouse": "AA"}}', encoding="utf-8"
    )

    interactions, families = assignment1.load_assignment_data(tmp_path, seed="sod1")

    assert interactions.loc[0, "preferredName_A"] == "SOD1"
    assert "SOD1" in families


def test_retrieve_uniprot_family_rejects_invalid_gene():
    with pytest.raises(ValueError, match="gene symbol"):
        assignment1.retrieve_uniprot_family("  ")


def test_retrieve_uniprot_family_filters_species_and_long_human_sequences(
    tmp_path, monkeypatch
):
    response_tsv = (
        "Entry\tGene Names (primary)\tGene Names\tOrganism (ID)\tOrganism\tLength\tSequence\n"
        "P001\tGENE1\tGENE1\t9606\tHomo sapiens\t4\tMSTP\n"
        "P002\tGENE1\tGENE1\t10090\tMus musculus\t4\tMSTQ\n"
        "P003\tGENE1\tGENE1\t10116\tRattus norvegicus\t4\tMSTQ\n"
        "P004\tGENE1\tGENE1\t9999\tOther species\t4\tMSTQ\n"
        f"P005\tGENE1\tGENE1\t9606\tHomo sapiens\t1001\t{'A' * 1001}\n"
        "P006\tOTHER\tOTHER GENE1\t9913\tBos taurus\t4\tWXYZ\n"
    )
    monkeypatch.setattr(assignment1, "UNIPROT_FIELDS", "test fields")

    class FakeResponse:
        text = response_tsv

        def raise_for_status(self):
            pass

    def fake_get(url, params, timeout):
        assert url == assignment1.UNIPROT_SEARCH_URL
        assert params["format"] == "tsv"
        assert "reviewed:true" in params["query"]
        return FakeResponse()

    monkeypatch.setattr(assignment1.requests, "get", fake_get)
    family = assignment1.retrieve_uniprot_family("GENE1", cache_dir=tmp_path)

    assert family == {"human": "MSTP", "mouse": "MSTQ", "rat": "MSTQ"}
    cached = json.loads((tmp_path / "GENE1.json").read_text(encoding="utf-8"))
    assert cached["retrieved_on"]
    assert cached["response_tsv"] == response_tsv


def test_retrieve_uniprot_family_uses_cache(tmp_path, monkeypatch):
    tsv = (
        "Entry\tGene Names (primary)\tGene Names\tOrganism (ID)\tOrganism\tLength\tSequence\n"
        "P001\tGENE1\tGENE1\t9606\tHomo sapiens\t4\tMSTP\n"
    )
    (tmp_path / "GENE1.json").write_text(
        json.dumps({"retrieved_on": "2026-12-09", "response_tsv": tsv}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        assignment1.requests,
        "get",
        lambda *args, **kwargs: pytest.fail("cached UniProt response should be used"),
    )

    assert assignment1.retrieve_uniprot_family("GENE1", cache_dir=tmp_path) == {
        "human": "MSTP"
    }


def test_retrieve_ppi_network_rejects_invalid_protein_lists():
    with pytest.raises(TypeError, match="sequence of gene names"):
        assignment1.retrieve_ppi_network("PCNA")
    with pytest.raises(ValueError, match="at least one"):
        assignment1.retrieve_ppi_network([])


def test_retrieve_ppi_network_filters_scores_and_caches(tmp_path, monkeypatch):
    rows = [
        {"preferredName_A": "PCNA", "preferredName_B": "GENE1", "score": 0.9},
        {"preferredName_A": "PCNA", "preferredName_B": "GENE2", "score": 0.69},
    ]
    monkeypatch.setattr(assignment1, "_wait_between_string_requests", lambda: None)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return rows

    def fake_post(url, data, timeout):
        assert url == assignment1.STRING_NETWORK_API_URL
        assert data["required_score"] == 700
        assert data["species"] == 9606
        return FakeResponse()

    monkeypatch.setattr(assignment1.requests, "post", fake_post)
    result = assignment1.retrieve_ppi_network(["PCNA", "GENE1"], cache_dir=tmp_path)

    assert result["preferredName_B"].tolist() == ["GENE1"]
    cache_files = list(tmp_path.glob("string_network_*.json"))
    assert len(cache_files) == 1
    assert json.loads(cache_files[0].read_text(encoding="utf-8"))["response"] == rows


def test_prepare_assignment1_data_rejects_blank_seed():
    with pytest.raises(ValueError, match="seed must be"):
        assignment1.prepare_assignment1_data(seed=" ")


def test_prepare_assignment1_data_writes_app_files(tmp_path, monkeypatch):
    partners = pd.DataFrame(
        {
            "preferredName_A": ["PCNA"] * 20,
            "preferredName_B": [f"GENE{i}" for i in range(1, 21)],
            "score": [0.95 - i / 1000 for i in range(20)],
        }
    )
    monkeypatch.setattr(assignment1, "retrieve_ppi_string", lambda *a, **k: partners)
    monkeypatch.setattr(
        assignment1,
        "retrieve_uniprot_family",
        lambda gene, **kwargs: {"human": "AA", "mouse": "AA", "rat": "AA"},
    )
    network_rows = pd.DataFrame(
        {
            "preferredName_A": ["PCNA", "PCNA"],
            "preferredName_B": ["GENE1", "GENE2"],
            "score": [0.95, 0.9],
        }
    )
    monkeypatch.setattr(assignment1, "retrieve_ppi_network", lambda *a, **k: network_rows)

    metadata = assignment1.prepare_assignment1_data(data_dir=tmp_path)

    assert len(metadata["proteins"]) == 21
    assert metadata["proteins"][0] == "PCNA"
    assert len(pd.read_csv(tmp_path / "PCNA_interactions.csv")) == 2
    saved_families = json.loads((tmp_path / "PCNA_families.json").read_text(encoding="utf-8"))
    assert len(saved_families) == 21
    assert json.loads((tmp_path / "PCNA_metadata.json").read_text(encoding="utf-8"))["seed"] == "PCNA"


def test_load_or_compute_family_results_rejects_invalid_input(tmp_path):
    with pytest.raises(TypeError, match="families must map"):
        assignment1.load_or_compute_family_results([], tmp_path / "alignment.json")


def test_load_or_compute_family_results_saves_and_reuses_cache(tmp_path, monkeypatch):
    families = {"PCNA": {"human": "AA", "mouse": "AA"}}
    cache_path = tmp_path / "alignment.json"
    result = assignment1.load_or_compute_family_results(families, cache_path)
    assert result["PCNA"]["sum_of_pairs_score"] == 4
    assert cache_path.is_file()

    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    assert len(payload["algorithm_hash"]) == 64
    payload["results"] = {"cached_marker": {"conservation_score": 1.25}}
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    reused = assignment1.load_or_compute_family_results(families, cache_path)
    assert reused == payload["results"]


def test_alignment_cache_invalidates_when_scoring_settings_change(tmp_path, monkeypatch):
    families = {"PCNA": {"human": "AA", "mouse": "AA"}}
    cache_path = tmp_path / "alignment.json"
    assignment1.load_or_compute_family_results(families, cache_path)
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    payload["results"] = {"stale_marker": {"conservation_score": 0.0}}
    cache_path.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setattr(assignment1, "_GAP_SCORE", -3)
    recomputed = assignment1.load_or_compute_family_results(families, cache_path)

    assert "PCNA" in recomputed
    assert "stale_marker" not in recomputed


