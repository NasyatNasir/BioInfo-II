"""Data retrieval helpers for SECB3103 Assignment 1."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import networkx as nx


STRING_API_URL = "https://string-db.org/api/json/interaction_partners"
STRING_CALLER_IDENTITY = "SECB3103_Assignment_1"
STRING_CACHE_DIR = Path(__file__).parent / "data" / "string"

# The assignment asks for at least one second between STRING API requests.
_last_string_request_time = 0.0


def _wait_between_string_requests() -> None:
    """Wait as needed so consecutive requests from this module are 1 s apart."""
    global _last_string_request_time

    elapsed = time.monotonic() - _last_string_request_time
    if elapsed < 1.0:
        time.sleep(1.0 - elapsed)
    _last_string_request_time = time.monotonic()


def retrieve_ppi_string(target_protein: str) -> pd.DataFrame:
    """Return human STRING interaction partners, ranked by combined score.

    The raw API response and its retrieval date are cached under ``data/string``.
    If that cache exists, it is used so the assignment app can run offline.
    The returned DataFrame contains STRING's partner rows with a numeric
    ``score`` column and scores of at least 0.7.

    Args:
        target_protein: Human gene symbol, for example ``"PCNA"``.

    Returns:
        A pandas DataFrame in descending combined-score order. STRING's order
        is retained when rows have tied scores.

    Raises:
        ValueError: If the protein name is empty or STRING returns an
            unexpected response structure.
        requests.HTTPError: If STRING returns an unsuccessful HTTP status.
        requests.RequestException: If the API request fails.
    """
    protein = target_protein.strip().upper()
    if not protein:
        raise ValueError("target_protein must not be empty")

    cache_path = STRING_CACHE_DIR / f"{protein}_interaction_partners.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        rows = cached["response"]
    else:
        params = {
            "identifiers": protein,
            "species": 9606,              # Homo sapiens
            "required_score": 700,        # STRING score scale: 700 = 0.7
            "limit": 1000,                # leave candidates for UniProt filtering
            "caller_identity": STRING_CALLER_IDENTITY,
        }

        _wait_between_string_requests()
        response = requests.get(STRING_API_URL, params=params, timeout=30)
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError("STRING returned an unexpected response; expected a list")

        STRING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_payload = {
            "retrieved_on": date.today().isoformat(),
            "query": protein,
            "parameters": params,
            "response": rows,
        }
        cache_path.write_text(
            json.dumps(cache_payload, indent=2),
            encoding="utf-8",
        )

    if not isinstance(rows, list):
        raise ValueError("Cached STRING response is malformed; expected a list")

    dataframe = pd.DataFrame(rows)
    if dataframe.empty:
        return dataframe

    required_columns = {
        "stringId_A",
        "stringId_B",
        "preferredName_A",
        "preferredName_B",
        "score",
    }
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "STRING response is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    dataframe["score"] = pd.to_numeric(dataframe["score"], errors="coerce")
    dataframe = dataframe.dropna(subset=["score"])
    dataframe = dataframe.loc[dataframe["score"] >= 0.7]

    # Stable sorting keeps the API's original order for tied scores.
    return dataframe.sort_values(
        "score", ascending=False, kind="stable"
    ).reset_index(drop=True)


# Alignment scores follow the assignment's lecture exercise.
_MATCH_SCORE = 2
_MISMATCH_SCORE = -1
_GAP_SCORE = -2


def _residue_score(residue_a: str, residue_b: str) -> int:
    return _MATCH_SCORE if residue_a == residue_b else _MISMATCH_SCORE


def _needleman_wunsch(sequence_a: str, sequence_b: str) -> tuple[str, str]:
    """Globally align two sequences with linear gaps and lecture scores."""
    rows, cols = len(sequence_a) + 1, len(sequence_b) + 1
    scores = [[0] * cols for _ in range(rows)]
    trace = [[""] * cols for _ in range(rows)]

    for i in range(1, rows):
        scores[i][0] = i * _GAP_SCORE
        trace[i][0] = "up"
    for j in range(1, cols):
        scores[0][j] = j * _GAP_SCORE
        trace[0][j] = "left"

    for i in range(1, rows):
        for j in range(1, cols):
            candidates = (
                (scores[i - 1][j - 1] + _residue_score(sequence_a[i - 1], sequence_b[j - 1]), "diag"),
                (scores[i - 1][j] + _GAP_SCORE, "up"),
                (scores[i][j - 1] + _GAP_SCORE, "left"),
            )
            scores[i][j], trace[i][j] = max(candidates, key=lambda item: item[0])

    aligned_a: list[str] = []
    aligned_b: list[str] = []
    i, j = len(sequence_a), len(sequence_b)
    while i or j:
        direction = trace[i][j]
        if direction == "diag":
            aligned_a.append(sequence_a[i - 1])
            aligned_b.append(sequence_b[j - 1])
            i -= 1
            j -= 1
        elif direction == "up":
            aligned_a.append(sequence_a[i - 1])
            aligned_b.append("-")
            i -= 1
        else:
            aligned_a.append("-")
            aligned_b.append(sequence_b[j - 1])
            j -= 1

    return "".join(reversed(aligned_a)), "".join(reversed(aligned_b))


def _pairwise_distance(sequence_a: str, sequence_b: str) -> float:
    """Estimate distance as one minus identity in a global alignment."""
    aligned_a, aligned_b = _needleman_wunsch(sequence_a, sequence_b)
    compared = [
        (a, b)
        for a, b in zip(aligned_a, aligned_b)
        if a != "-" and b != "-"
    ]
    if not compared:
        return 1.0
    identity = sum(a == b for a, b in compared) / len(compared)
    return 1.0 - identity


def _profile_column_score(column_a: str, column_b: str) -> int:
    """Sum residue/gap scores over all sequence pairs in two profile columns."""
    score = 0
    for residue_a in column_a:
        for residue_b in column_b:
            if residue_a == "-" and residue_b == "-":
                continue
            if residue_a == "-" or residue_b == "-":
                score += _GAP_SCORE
            else:
                score += _residue_score(residue_a, residue_b)
    return score


def _profile_gap_score(column: str, opposite_profile_size: int) -> int:
    """Score aligning a profile column against gaps in the other profile."""
    residues = sum(character != "-" for character in column)
    return residues * opposite_profile_size * _GAP_SCORE


def _align_profiles(
    profile_a: dict[str, str], profile_b: dict[str, str]
) -> dict[str, str]:
    """Merge two existing MSAs using a sum-of-pairs profile score."""
    names_a, names_b = list(profile_a), list(profile_b)
    length_a = len(next(iter(profile_a.values())))
    length_b = len(next(iter(profile_b.values())))
    size_a, size_b = len(names_a), len(names_b)
    columns_a = ["".join(profile_a[name][i] for name in names_a) for i in range(length_a)]
    columns_b = ["".join(profile_b[name][j] for name in names_b) for j in range(length_b)]

    scores = [[0] * (length_b + 1) for _ in range(length_a + 1)]
    trace = [[""] * (length_b + 1) for _ in range(length_a + 1)]
    for i in range(1, length_a + 1):
        scores[i][0] = scores[i - 1][0] + _profile_gap_score(columns_a[i - 1], size_b)
        trace[i][0] = "up"
    for j in range(1, length_b + 1):
        scores[0][j] = scores[0][j - 1] + _profile_gap_score(columns_b[j - 1], size_a)
        trace[0][j] = "left"

    for i in range(1, length_a + 1):
        for j in range(1, length_b + 1):
            candidates = (
                (scores[i - 1][j - 1] + _profile_column_score(columns_a[i - 1], columns_b[j - 1]), "diag"),
                (scores[i - 1][j] + _profile_gap_score(columns_a[i - 1], size_b), "up"),
                (scores[i][j - 1] + _profile_gap_score(columns_b[j - 1], size_a), "left"),
            )
            scores[i][j], trace[i][j] = max(candidates, key=lambda item: item[0])

    operations: list[str] = []
    i, j = length_a, length_b
    while i or j:
        direction = trace[i][j]
        operations.append(direction)
        if direction == "diag":
            i -= 1
            j -= 1
        elif direction == "up":
            i -= 1
        else:
            j -= 1
    operations.reverse()

    merged = {name: [] for name in names_a + names_b}
    i = j = 0
    for operation in operations:
        if operation in ("diag", "up"):
            for name in names_a:
                merged[name].append(profile_a[name][i])
            i += 1
        else:
            for name in names_a:
                merged[name].append("-")

        if operation in ("diag", "left"):
            for name in names_b:
                merged[name].append(profile_b[name][j])
            j += 1
        else:
            for name in names_b:
                merged[name].append("-")

    return {name: "".join(sequence) for name, sequence in merged.items()}


def build_msa(sequences: Mapping[str, str] | Sequence[str]) -> dict[str, str]:
    """Progressively align a family using an UPGMA guide tree.

    This is a student-written, simplified ClustalW-style method: pairwise
    Needleman-Wunsch alignments estimate sequence distances, UPGMA builds a
    guide tree, and profiles are merged progressively with a sum-of-pairs
    score. It uses linear gaps (match +2, mismatch -1, gap -2).

    Args:
        sequences: Mapping of sequence names to raw sequences, or a sequence
            of raw sequences (which will be named ``seq_1``, ``seq_2``, ...).

    Returns:
        Mapping from each input name to its aligned sequence, all equal length.
    """
    if isinstance(sequences, Mapping):
        raw = {str(name): str(sequence) for name, sequence in sequences.items()}
    elif isinstance(sequences, Sequence) and not isinstance(sequences, (str, bytes)):
        raw = {f"seq_{index + 1}": str(sequence) for index, sequence in enumerate(sequences)}
    else:
        raise TypeError("sequences must be a mapping or a sequence of strings")

    if not raw:
        raise ValueError("at least one sequence is required")
    cleaned: dict[str, str] = {}
    for name, sequence in raw.items():
        sequence = "".join(sequence.split()).upper()
        if not sequence:
            raise ValueError(f"sequence {name!r} is empty")
        if "-" in sequence:
            raise ValueError(f"sequence {name!r} already contains alignment gaps")
        cleaned[name] = sequence
    if len(cleaned) == 1:
        name, sequence = next(iter(cleaned.items()))
        return {name: sequence}

    names = list(cleaned)
    distances: dict[tuple[int, int], float] = {}
    clusters: dict[int, dict[str, str]] = {
        index: {name: cleaned[name]} for index, name in enumerate(names)
    }
    members: dict[int, tuple[str, ...]] = {
        index: (name,) for index, name in enumerate(names)
    }
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            distances[(i, j)] = _pairwise_distance(cleaned[names[i]], cleaned[names[j]])

    next_cluster_id = len(names)
    while len(clusters) > 1:
        cluster_ids = sorted(clusters)
        best_pair: tuple[int, int] | None = None
        best_distance = math.inf
        for position, cluster_a in enumerate(cluster_ids):
            for cluster_b in cluster_ids[position + 1 :]:
                pair = (cluster_a, cluster_b)
                if distances[pair] < best_distance:
                    best_distance = distances[pair]
                    best_pair = pair

        assert best_pair is not None
        cluster_a, cluster_b = best_pair
        merged_profile = _align_profiles(clusters[cluster_a], clusters[cluster_b])
        merged_members = members[cluster_a] + members[cluster_b]

        for other in cluster_ids:
            if other in best_pair:
                continue
            d_a = distances[tuple(sorted((cluster_a, other)))]
            d_b = distances[tuple(sorted((cluster_b, other)))]
            n_a, n_b = len(members[cluster_a]), len(members[cluster_b])
            distances[tuple(sorted((next_cluster_id, other)))] = (
                d_a * n_a + d_b * n_b
            ) / (n_a + n_b)

        del clusters[cluster_a], clusters[cluster_b]
        del members[cluster_a], members[cluster_b]
        clusters[next_cluster_id] = merged_profile
        members[next_cluster_id] = merged_members
        next_cluster_id += 1

    aligned = next(iter(clusters.values()))
    aligned_lengths = {len(sequence) for sequence in aligned.values()}
    if len(aligned_lengths) != 1:
        raise RuntimeError("internal error: progressive alignment lengths differ")
    return aligned


def _alignment_rows(alignment: Mapping[str, str] | Sequence[str]) -> list[str]:
    if isinstance(alignment, Mapping):
        rows = [str(sequence) for sequence in alignment.values()]
    elif isinstance(alignment, Sequence) and not isinstance(alignment, (str, bytes)):
        rows = [str(sequence) for sequence in alignment]
    else:
        raise TypeError("alignment must be a mapping or a sequence of aligned strings")
    if not rows:
        raise ValueError("alignment must contain at least one sequence")
    lengths = {len(row) for row in rows}
    if len(lengths) != 1:
        raise ValueError("all aligned sequences must have the same length")
    return rows


def sp_score(alignment: Mapping[str, str] | Sequence[str]) -> int:
    """Return the linear-gap sum-of-pairs score for an alignment."""
    rows = _alignment_rows(alignment)
    score = 0
    for i, row_a in enumerate(rows):
        for row_b in rows[i + 1 :]:
            for residue_a, residue_b in zip(row_a, row_b):
                if residue_a == "-" and residue_b == "-":
                    continue
                if residue_a == "-" or residue_b == "-":
                    score += _GAP_SCORE
                else:
                    score += _residue_score(residue_a, residue_b)
    return score


def column_entropy(column: str) -> float:
    """Return Shannon entropy in bits for a column, ignoring gap characters."""
    residues = [residue for residue in column if residue != "-"]
    if not residues:
        return 0.0
    counts = pd.Series(residues).value_counts()
    total = len(residues)
    return -sum((count / total) * math.log2(count / total) for count in counts)


def conservation_score(alignment: Mapping[str, str] | Sequence[str]) -> float:
    """Mean log2(20) minus entropy over columns with at most 50% gaps.

    Returns NaN if no column passes the gap threshold.
    """
    rows = _alignment_rows(alignment)
    n_sequences = len(rows)
    usable_scores: list[float] = []
    for column_index in range(len(rows[0])):
        column = [row[column_index] for row in rows]
        if column.count("-") / n_sequences <= 0.5:
            usable_scores.append(math.log2(20) - column_entropy("".join(column)))
    return sum(usable_scores) / len(usable_scores) if usable_scores else math.nan


def analyze_families(
    families: Mapping[str, Mapping[str, str] | Sequence[str]],
) -> dict[str, dict[str, object]]:
    """Build an MSA and calculate alignment/conservation metrics per family.

    ``families`` maps each protein name to its species-name/sequence mapping
    (or to a list of sequences). The result keeps each alignment alongside its
    sum-of-pairs score, column entropies, and family conservation score.
    """
    if not isinstance(families, Mapping):
        raise TypeError("families must map protein names to sequence families")

    results: dict[str, dict[str, object]] = {}
    for protein, sequences in families.items():
        alignment = build_msa(sequences)
        rows = _alignment_rows(alignment)
        column_entropies = [
            column_entropy("".join(row[index] for row in rows))
            for index in range(len(rows[0]))
        ]
        results[protein] = {
            "alignment": alignment,
            "sum_of_pairs_score": sp_score(alignment),
            "column_entropies": column_entropies,
            "conservation_score": conservation_score(alignment),
        }
    return results


def generate_network(dataframe: pd.DataFrame) -> nx.Graph:
    """Build an undirected protein interaction graph from STRING rows.

    The DataFrame must contain ``preferredName_A``, ``preferredName_B``, and
    ``score`` columns. Edges below the assignment's 0.7 combined-score cutoff
    are excluded. Each edge stores ``weight`` as STRING confidence and
    ``distance`` as its inverse for shortest-path centrality calculations.
    """
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame")

    required_columns = {"preferredName_A", "preferredName_B", "score"}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "interaction DataFrame is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    graph = nx.Graph()
    for row in dataframe[["preferredName_A", "preferredName_B", "score"]].itertuples(
        index=False, name=None
    ):
        protein_a, protein_b, raw_score = row
        if pd.isna(protein_a) or pd.isna(protein_b):
            raise ValueError("protein names cannot be missing")
        protein_a, protein_b = str(protein_a).strip(), str(protein_b).strip()
        if not protein_a or not protein_b:
            raise ValueError("protein names cannot be empty")

        try:
            score = float(raw_score)
        except (TypeError, ValueError) as error:
            raise ValueError("interaction scores must be numeric") from error
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("interaction scores must be finite values from 0 to 1")
        if score < 0.7:
            continue

        graph.add_edge(protein_a, protein_b, weight=score, distance=1.0 / score)

    return graph


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """Calculate the five assignment centralities for every graph node.

    Degree and betweenness use the graph topology. Closeness and betweenness
    use inverse-confidence edge distances, while eigenvector centrality and
    PageRank use STRING confidence as edge strength. The result has one row
    per protein and columns ``degree``, ``betweenness``, ``closeness``,
    ``eigenvector``, and ``pagerank``.
    """
    if not isinstance(network_graph, nx.Graph):
        raise TypeError("network_graph must be a NetworkX graph")

    columns = ["degree", "betweenness", "closeness", "eigenvector", "pagerank"]
    if network_graph.number_of_nodes() == 0:
        return pd.DataFrame(columns=columns, index=pd.Index([], name="protein"))

    betweenness = nx.betweenness_centrality(
        network_graph, normalized=True, weight="distance"
    )
    closeness = nx.closeness_centrality(network_graph, distance="distance")
    try:
        eigenvector = nx.eigenvector_centrality(
            network_graph, max_iter=1000, weight="weight"
        )
    except nx.PowerIterationFailedConvergence as error:
        raise RuntimeError("eigenvector centrality did not converge") from error
    pagerank = nx.pagerank(network_graph, weight="weight")

    result = pd.DataFrame(
        {
            "degree": nx.degree_centrality(network_graph),
            "betweenness": betweenness,
            "closeness": closeness,
            "eigenvector": eigenvector,
            "pagerank": pagerank,
        }
    )
    result.index.name = "protein"
    return result[columns]


