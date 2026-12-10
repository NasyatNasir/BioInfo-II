"""Data retrieval helpers for SECB3103 Assignment 1."""

from __future__ import annotations

import json
import csv
import hashlib
import io
import math
import marshal
import re
import time
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
import pandas as pd
import requests
import networkx as nx
from scipy.stats import spearmanr


STRING_API_URL = "https://string-db.org/api/json/interaction_partners"
STRING_NETWORK_API_URL = "https://string-db.org/api/json/network"
STRING_CALLER_IDENTITY = "SECB3103_Assignment_1"
STRING_CACHE_DIR = Path(__file__).parent / "data" / "string"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
UNIPROT_FIELDS = "accession,gene_primary,gene_names,organism_id,organism_name,length,sequence"
SPECIES = {
    9606: "human",
    10090: "mouse",
    10116: "rat",
    9913: "bovine",
    9031: "chicken",
    8355: "african_clawed_frog",
    7955: "zebrafish",
    7227: "fruit_fly",
}
ASSIGNMENT_DATA_DIR = Path(__file__).parent / "data" / "assignment1"
ASSIGNMENT_SEED = "PCNA"

# The assignment asks for at least one second between STRING API requests.
_last_string_request_time = 0.0


def _wait_between_string_requests() -> None:
    """Wait as needed so consecutive requests from this module are 1 s apart."""
    global _last_string_request_time

    elapsed = time.monotonic() - _last_string_request_time
    if elapsed < 1.0:
        time.sleep(1.0 - elapsed)
    _last_string_request_time = time.monotonic()


def retrieve_ppi_string(target_protein: str, refresh: bool = False) -> pd.DataFrame:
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
    if cache_path.exists() and not refresh:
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


def retrieve_uniprot_family(
    gene_name: str,
    cache_dir: str | Path | None = None,
    refresh: bool = False,
) -> dict[str, str]:
    """Retrieve reviewed UniProt sequences for one exact gene across species.

    Results are cached with their retrieval date. One reviewed entry is kept
    per species, preferring an entry whose primary gene name exactly matches
    the query. Human entries longer than 1,000 residues are excluded.
    """
    gene = gene_name.strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]+", gene):
        raise ValueError("gene_name must be a non-empty gene symbol")

    cache_root = Path(cache_dir) if cache_dir is not None else ASSIGNMENT_DATA_DIR / "raw" / "uniprot"
    cache_path = cache_root / f"{gene}.json"
    if cache_path.is_file() and not refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        response_text = payload["response_tsv"]
    else:
        species_query = " OR ".join(
            f"organism_id:{taxon_id}" for taxon_id in SPECIES
        )
        query = (
            f"reviewed:true AND gene_exact:{gene} "
            f"AND ({species_query})"
        )
        params = {
            "query": query,
            "fields": UNIPROT_FIELDS,
            "format": "tsv",
            "size": 500,
        }
        response = requests.get(UNIPROT_SEARCH_URL, params=params, timeout=60)
        response.raise_for_status()
        response_text = response.text
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "retrieved_on": date.today().isoformat(),
                    "gene_name": gene,
                    "parameters": params,
                    "response_tsv": response_text,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    table = list(csv.reader(io.StringIO(response_text), delimiter="\t"))
    if len(table) < 2:
        return {}

    best_by_species: dict[str, tuple[tuple[int, int, str], str]] = {}
    for row in table[1:]:
        if len(row) < 7:
            continue
        accession, primary_gene, gene_names, organism_id, _organism, length, sequence = row[:7]
        try:
            taxon_id = int(organism_id)
            residue_count = int(length)
        except ValueError:
            continue
        species_name = SPECIES.get(taxon_id)
        if species_name is None or not sequence:
            continue

        # The assignment asks for the same gene name. Match UniProt's primary
        # gene field, not a secondary synonym that can name an unrelated gene.
        if primary_gene.upper() != gene:
            continue
        if species_name == "human" and residue_count > 1000:
            continue

        # Make selection deterministic if UniProt returns multiple entries.
        rank = (0 if primary_gene.upper() == gene else 1, -residue_count, accession)
        current = best_by_species.get(species_name)
        if current is None or rank < current[0]:
            best_by_species[species_name] = (rank, sequence)

    return {species: value[1] for species, value in best_by_species.items()}


def retrieve_ppi_network(
    proteins: Sequence[str],
    cache_dir: str | Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Retrieve STRING interactions within a protein set at score >= 0.7."""
    if isinstance(proteins, (str, bytes)) or not isinstance(proteins, Sequence):
        raise TypeError("proteins must be a sequence of gene names")
    names = [str(protein).strip().upper() for protein in proteins]
    if not names or any(not name for name in names):
        raise ValueError("proteins must contain at least one non-empty gene name")

    cache_root = Path(cache_dir) if cache_dir is not None else ASSIGNMENT_DATA_DIR / "raw"
    cache_id = hashlib.sha1("\0".join(names).encode("utf-8")).hexdigest()[:12]
    cache_path = cache_root / f"string_network_{cache_id}.json"
    if cache_path.is_file() and not refresh:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        rows = payload["response"]
    else:
        params = {
            "identifiers": "\r".join(names),
            "species": 9606,
            "required_score": 700,
            "caller_identity": STRING_CALLER_IDENTITY,
        }
        _wait_between_string_requests()
        response = requests.post(STRING_NETWORK_API_URL, data=params, timeout=60)
        response.raise_for_status()
        rows = response.json()
        if not isinstance(rows, list):
            raise ValueError("STRING network response was not a list")
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "retrieved_on": date.today().isoformat(),
                    "proteins": names,
                    "parameters": params,
                    "response": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if not rows:
        return pd.DataFrame(
            columns=["stringId_A", "stringId_B", "preferredName_A", "preferredName_B", "score"]
        )
    dataframe = pd.DataFrame(rows)
    required = {"preferredName_A", "preferredName_B", "score"}
    if required.difference(dataframe.columns):
        raise ValueError("STRING network response is missing interaction columns")
    dataframe["score"] = pd.to_numeric(dataframe["score"], errors="coerce")
    dataframe = dataframe.dropna(subset=["score"])
    return dataframe.loc[dataframe["score"] >= 0.7].reset_index(drop=True)


def prepare_assignment1_data(
    seed: str = ASSIGNMENT_SEED,
    data_dir: str | Path = ASSIGNMENT_DATA_DIR,
    refresh: bool = False,
) -> dict[str, object]:
    """Run Task 1 and save the curated files consumed by the app page."""
    seed_gene = seed.strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]+", seed_gene):
        raise ValueError("seed must be a non-empty gene symbol")

    directory = Path(data_dir)
    raw_directory = directory / "raw"
    raw_directory.mkdir(parents=True, exist_ok=True)
    partner_table = retrieve_ppi_string(seed_gene, refresh=refresh)

    seed_family = retrieve_uniprot_family(
        seed_gene, cache_dir=raw_directory / "uniprot", refresh=refresh
    )
    if len(seed_family) < 3 or "human" not in seed_family:
        raise ValueError(
            f"Seed {seed_gene} does not have reviewed sequences in at least three "
            "required species, including a human sequence of at most 1,000 residues"
        )

    selected_genes = [seed_gene]
    families: dict[str, dict[str, str]] = {seed_gene: seed_family}
    seen = {seed_gene}
    for row in partner_table.itertuples(index=False):
        name_a = str(getattr(row, "preferredName_A", "")).strip().upper()
        name_b = str(getattr(row, "preferredName_B", "")).strip().upper()
        if name_a == seed_gene:
            partner = name_b
        elif name_b == seed_gene:
            partner = name_a
        else:
            # The interaction_partners endpoint reports the query as protein A.
            partner = name_b
        if not partner or partner in seen:
            continue
        seen.add(partner)

        family = retrieve_uniprot_family(
            partner, cache_dir=raw_directory / "uniprot", refresh=refresh
        )
        if len(family) >= 3 and "human" in family:
            selected_genes.append(partner)
            families[partner] = family
            if len(selected_genes) == 21:
                break

    if len(selected_genes) < 21:
        raise ValueError(
            f"Only {len(selected_genes) - 1} qualifying partners were found for "
            f"{seed_gene}; 20 are required. Check the retrieved data and try again."
        )

    interactions = retrieve_ppi_network(
        selected_genes, cache_dir=raw_directory, refresh=refresh
    )
    directory.mkdir(parents=True, exist_ok=True)
    interactions.to_csv(directory / f"{seed_gene}_interactions.csv", index=False)
    (directory / f"{seed_gene}_families.json").write_text(
        json.dumps(families, indent=2), encoding="utf-8"
    )
    metadata = {
        "retrieved_on": date.today().isoformat(),
        "seed": seed_gene,
        "proteins": selected_genes,
        "species": list(SPECIES.values()),
        "string_score_cutoff": 0.7,
        "uniprot_reviewed_only": True,
        "interaction_count": len(interactions),
    }
    (directory / f"{seed_gene}_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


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


def _alignment_implementation_hash() -> str:
    """Fingerprint alignment/scoring bytecode and score settings for cache invalidation."""
    functions = (
        _needleman_wunsch,
        _pairwise_distance,
        _profile_column_score,
        _profile_gap_score,
        _align_profiles,
        build_msa,
        sp_score,
        column_entropy,
        conservation_score,
        analyze_families,
    )
    digest = hashlib.sha256()
    for function in functions:
        digest.update(function.__qualname__.encode("utf-8"))
        digest.update(marshal.dumps(function.__code__))
    digest.update(f"{_MATCH_SCORE}|{_MISMATCH_SCORE}|{_GAP_SCORE}".encode("ascii"))
    return digest.hexdigest()


def load_or_compute_family_results(
    families: Mapping[str, Mapping[str, str] | Sequence[str]],
    cache_path: str | Path,
) -> dict[str, dict[str, object]]:
    """Reuse saved alignments when the input families have not changed."""
    if not isinstance(families, Mapping):
        raise TypeError("families must map protein names to sequence families")
    path = Path(cache_path)
    canonical_input = json.dumps(families, sort_keys=True, separators=(",", ":"))
    family_hash = hashlib.sha256(canonical_input.encode("utf-8")).hexdigest()
    algorithm_hash = _alignment_implementation_hash()

    if path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if (
                cached.get("family_hash") == family_hash
                and cached.get("algorithm_hash") == algorithm_hash
            ):
                return cached["results"]
        except (json.JSONDecodeError, KeyError, TypeError):
            pass

    results = analyze_families(families)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "computed_on": date.today().isoformat(),
                "family_hash": family_hash,
                "algorithm_hash": algorithm_hash,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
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

    Degree uses unweighted graph topology. Betweenness and closeness use
    inverse-confidence edge distances. Eigenvector centrality and PageRank use
    STRING confidence as edge strength. The result has one row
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


def load_assignment_data(
    data_dir: str | Path = ASSIGNMENT_DATA_DIR,
    seed: str = ASSIGNMENT_SEED,
) -> tuple[pd.DataFrame, dict[str, dict[str, str] | list[str]]]:
    """Load the curated Task 1 interaction table and sequence families.

    Expected files are ``{seed}_interactions.csv`` and ``{seed}_families.json``.
    The CSV needs STRING columns ``preferredName_A``, ``preferredName_B``, and
    ``score``. The JSON maps each protein to a mapping of species names to
    sequences, or a list of sequences.
    """
    seed_gene = seed.strip().upper()
    if not re.fullmatch(r"[A-Z0-9_-]+", seed_gene):
        raise ValueError("seed must be a non-empty gene symbol")

    directory = Path(data_dir)
    interactions_path = directory / f"{seed_gene}_interactions.csv"
    families_path = directory / f"{seed_gene}_families.json"
    missing = [path.name for path in (interactions_path, families_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing curated {seed_gene} data file(s) in {directory}: " + ", ".join(missing)
        )

    interactions = pd.read_csv(interactions_path)
    required_columns = {"preferredName_A", "preferredName_B", "score"}
    missing_columns = required_columns.difference(interactions.columns)
    if missing_columns:
        raise ValueError(
            "interaction CSV is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    families = json.loads(families_path.read_text(encoding="utf-8"))
    if not isinstance(families, dict):
        raise ValueError("families JSON must be an object mapping proteins to sequences")
    for protein, sequences in families.items():
        if not isinstance(protein, str) or not protein.strip():
            raise ValueError("family protein names must be non-empty strings")
        if not isinstance(sequences, (dict, list)):
            raise ValueError(f"family {protein!r} must contain a mapping or list of sequences")
    return interactions, families


def _get_or_calculate_family_results(
    families: dict[str, dict[str, str] | list[str]],
    seed: str = ASSIGNMENT_SEED,
) -> dict[str, dict[str, object]]:
    """Calculate family alignments once per Streamlit session."""
    seed_gene = seed.strip().upper()
    cache_key = f"assignment1_family_results_{seed_gene}"
    if cache_key not in st.session_state:
        with st.spinner("Building alignments and calculating conservation scores..."):
            st.session_state[cache_key] = load_or_compute_family_results(
                families,
                ASSIGNMENT_DATA_DIR / f"{seed_gene}_alignment_results.json",
            )
    return st.session_state[cache_key]


def show() -> None:
    """Render the Assignment 1 conservation and connectivity page."""
    st.header("Assignment 1: Conservation & Connectivity")
    st.caption("STRING human interaction network")
    st.write(
        "Explore whether proteins with more interaction partners are also more "
        "conserved across species."
    )
    st.divider()

    seed_input = st.text_input(
        "Seed protein gene symbol",
        value=ASSIGNMENT_SEED,
        help="Enter the seed gene assigned by the last digit of your matric number.",
        key="assignment1_seed_input",
    )
    seed_gene = seed_input.strip().upper()
    if not seed_gene:
        st.warning("Enter a seed gene symbol to continue.")
        return
    st.caption(f"Current seed: {seed_gene}")

    if st.button(
        f"Run Task 1: Retrieve and prepare {seed_gene} data",
        type="primary",
        use_container_width=True,
        key="assignment1_prepare_data",
    ):
        try:
            with st.spinner(
                "Retrieving STRING partners, checking UniProt families, and saving data..."
            ):
                prepare_assignment1_data(seed=seed_gene)
        except (requests.RequestException, ValueError, OSError) as error:
            st.error(f"Task 1 data preparation failed: {error}")
            return
        st.session_state.pop(f"assignment1_family_results_{seed_gene}", None)
        st.success("Task 1 data saved. Loading the Assignment 1 analysis...")
        st.rerun()

    try:
        interactions, families = load_assignment_data(seed=seed_gene)
        graph = generate_network(interactions)
        graph.add_nodes_from(families)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        st.info(
            f"The {seed_gene} dataset has not been prepared yet. Click the Task 1 button "
            "above to retrieve the STRING and UniProt data and create the required files."
        )
        st.code(
            f"data/assignment1/{seed_gene}_interactions.csv\n"
            f"data/assignment1/{seed_gene}_families.json",
            language=None,
        )
        st.caption(str(error))
        return

    centralities = get_centralities(graph)
    with st.container(border=True):
        st.markdown("**PPI network summary**")
        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Seed protein", seed_gene)
        metric2.metric("Nodes", graph.number_of_nodes())
        metric3.metric("Edges", graph.number_of_edges())

    left, right = st.columns([1.15, 1])
    with left:
        with st.container(border=True):
            st.subheader("Protein interaction network")
            figure, axis = plt.subplots(figsize=(7, 5))
            positions = nx.spring_layout(graph, seed=42, weight="weight")
            edge_scores = [graph[u][v].get("weight", 0.7) for u, v in graph.edges]
            nx.draw_networkx_nodes(
                graph, positions, node_size=800, node_color="#d8ecf3", ax=axis
            )
            nx.draw_networkx_edges(
                graph,
                positions,
                width=[1.0 + 2.5 * score for score in edge_scores],
                edge_color="#7795a1",
                ax=axis,
            )
            nx.draw_networkx_labels(
                graph, positions, font_size=8, font_weight="bold", ax=axis
            )
            axis.set_axis_off()
            st.pyplot(figure, use_container_width=True)
            plt.close(figure)
            st.markdown("**Interaction table**")
            st.dataframe(
                interactions.sort_values("score", ascending=False, kind="stable"),
                use_container_width=True,
                hide_index=True,
                height=350,
            )

    with right:
        with st.container(border=True):
            st.subheader("Centrality measures")
            st.caption(
                "Degree, betweenness, closeness, eigenvector centrality, and PageRank."
            )
            st.dataframe(
                centralities.sort_values("degree", ascending=False).round(4),
                column_config={
                    "degree": st.column_config.NumberColumn(
                        "Degree",
                        help="Normalized number of direct interaction partners; higher means more partners.",
                    ),
                    "betweenness": st.column_config.NumberColumn(
                        "Betweenness",
                        help="How often the protein lies on shortest paths, weighted by inverse STRING confidence.",
                    ),
                    "closeness": st.column_config.NumberColumn(
                        "Closeness",
                        help="How near the protein is to the rest of the network using inverse-confidence distances.",
                    ),
                    "eigenvector": st.column_config.NumberColumn(
                        "Eigenvector",
                        help="Higher when connected to other highly connected proteins.",
                    ),
                    "pagerank": st.column_config.NumberColumn(
                        "PageRank",
                        help="Network importance based on the protein's links and its neighbors' importance.",
                    ),
                },
                use_container_width=True,
                # The graph sits above the interaction table in the left box;
                # give this table enough height to reach their combined bottom.
                height=850,
            )

    top_descriptions = {
        "degree": "These proteins have the most direct interaction partners in this network.",
        "betweenness": "These proteins most often bridge shortest routes; stronger-confidence links count as shorter routes.",
        "closeness": "These proteins have the smallest total inverse-confidence distance to the rest of the network.",
        "eigenvector": "These proteins are connected to other proteins with high connectivity themselves.",
        "pagerank": "These proteins receive high scores from their own links and the importance of their neighbors.",
    }
    with st.container(border=True):
        st.subheader("Top proteins by centrality")
        for measure, explanation in top_descriptions.items():
            leaders = centralities[measure].sort_values(
                ascending=False, kind="stable"
            ).head(3)
            ranked = ", ".join(
                f"{protein} ({score:.3f})" for protein, score in leaders.items()
            )
            st.markdown(f"**{measure.replace('_', ' ').title()}:** {ranked}. {explanation}")

    st.subheader("Conservation")
    family_results = _get_or_calculate_family_results(families, seed=seed_gene)
    protein_names = list(family_results)
    default_index = protein_names.index(seed_gene) if seed_gene in protein_names else 0
    selected_protein = st.selectbox(
        "Choose a protein family",
        protein_names,
        index=default_index,
        key=f"assignment1_selected_protein_{seed_gene}",
    )
    selected_result = family_results[selected_protein]
    alignment = selected_result["alignment"]
    aligned_rows = _alignment_rows(alignment)
    aligned_names = list(alignment)

    with st.container(border=True):
        st.metric("Family conservation score", f'{selected_result["conservation_score"]:.4f}')
        st.markdown("**Multiple sequence alignment**")
        alignment_length = len(aligned_rows[0])
        name_width = max(len(name) for name in aligned_names)
        block_width = 50
        msa_blocks = []
        for start in range(0, alignment_length, block_width):
            end = min(start + block_width, alignment_length)
            msa_blocks.append(f"Positions {start + 1}-{end}")
            for name, row in zip(aligned_names, aligned_rows):
                msa_blocks.append(f"{name:<{name_width}}  {row[start:end]}")
            msa_blocks.append("")
        st.code("\n".join(msa_blocks), language=None)
        column_rows = []
        for position in range(len(aligned_rows[0])):
            column = "".join(row[position] for row in aligned_rows)
            gap_fraction = column.count("-") / len(column)
            entropy = column_entropy(column)
            column_rows.append(
                {
                    "Alignment position": position + 1,
                    "Residues": column,
                    "Gap fraction": gap_fraction,
                    "Entropy (bits)": entropy,
                    "Conservation": math.log2(20) - entropy if gap_fraction <= 0.5 else None,
                }
            )
        st.markdown("**Per-column conservation**")
        column_df = pd.DataFrame(column_rows)
        valid_columns = column_df.dropna(subset=["Conservation"])
        if not valid_columns.empty:
            figure, axis = plt.subplots(figsize=(12, 3.5))
            positions = column_df["Alignment position"]
            scores = column_df["Conservation"]
            smooth_scores = scores.rolling(window=10, center=True, min_periods=1).mean()
            axis.plot(
                positions,
                scores,
                color="#8bb9c7",
                linewidth=0.8,
                alpha=0.65,
                label="Per-column score",
            )
            axis.plot(
                positions,
                smooth_scores,
                color="#16697a",
                linewidth=2,
                label="10-column rolling mean",
            )
            axis.set_xlabel("Alignment position")
            axis.set_ylabel("Conservation score")
            axis.set_title("Conservation across the alignment")
            axis.grid(alpha=0.2)
            axis.legend(loc="upper right")
            st.pyplot(figure, use_container_width=True)
            plt.close(figure)
        else:
            st.info("No alignment columns pass the 50% gap rule, so there are no scores to plot.")
        st.dataframe(
            column_df,
            use_container_width=True,
            hide_index=True,
            height=400,
        )

    st.subheader("Analysis and interpretation")
    combined = centralities.join(
        pd.Series(
            {
                protein: result["conservation_score"]
                for protein, result in family_results.items()
            },
            name="conservation",
        ),
        how="inner",
    ).dropna(subset=["conservation"])
    centrality_names = ["degree", "betweenness", "closeness", "eigenvector", "pagerank"]
    if combined.empty:
        st.warning("There are no proteins shared by the interaction and sequence data.")
        return

    selected_measure = st.selectbox(
        "Centrality measure for the scatter plot",
        centrality_names,
        format_func=lambda name: name.replace("_", " ").title(),
        key="assignment1_selected_centrality",
    )
    spearman_rows = []
    for measure in centrality_names:
        rho, p_value = spearmanr(
            combined[measure], combined["conservation"], alternative="two-sided"
        )
        spearman_rows.append(
            {
                "measure": measure,
                "Spearman rho": rho,
                "p-value": p_value,
            }
        )
    spearman_table = pd.DataFrame(spearman_rows).set_index("measure")

    with st.container(border=True):
        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.scatter(combined[selected_measure], combined["conservation"], color="#24758a")
        for protein, row in combined.iterrows():
            axis.annotate(protein, (row[selected_measure], row["conservation"]), fontsize=7)
        axis.set_xlabel(selected_measure.replace("_", " ").title())
        axis.set_ylabel("Conservation score")
        axis.set_title("Conservation vs. centrality")
        axis.grid(alpha=0.2)
        st.pyplot(figure, use_container_width=True)
        plt.close(figure)

        st.markdown("**Spearman correlations with conservation**")
        st.dataframe(spearman_table.round(4), use_container_width=True)

        degree_rho = spearman_table.loc["degree", "Spearman rho"]
        degree_p_value = spearman_table.loc["degree", "p-value"]
        family_size = pd.Series(
            {protein: len(families[protein]) for protein in combined.index},
            name="family_size",
        )
        family_size_rho, family_size_p_value = spearmanr(
            family_size, combined["conservation"], alternative="two-sided"
        )
        if pd.isna(degree_rho) or pd.isna(degree_p_value):
            direct_answer = "No reliable association estimate could be calculated for degree."
        elif degree_p_value >= 0.05 and abs(degree_rho) < 0.2:
            direct_answer = (
                f"No clear association (ρ = {degree_rho:.3f}, p = {degree_p_value:.3f}; "
                "not significant at α = 0.05)."
            )
        elif degree_p_value >= 0.05:
            direction = "positive" if degree_rho > 0 else "negative"
            direct_answer = (
                f"Weak {direction} association, not significant "
                f"(ρ = {degree_rho:.3f}, p = {degree_p_value:.3f}; α = 0.05)."
            )
        else:
            direction = "positive" if degree_rho > 0 else "negative"
            direct_answer = (
                f"Statistically significant {direction} association "
                f"(ρ = {degree_rho:.3f}, p = {degree_p_value:.3f}; α = 0.05)."
            )
        if pd.isna(family_size_rho):
            family_conclusion = "family size could not be compared with conservation"
        elif abs(family_size_rho) < 0.2:
            family_conclusion = "the number of reviewed species sequences per family also shows little association with conservation, so this set does not support the claim that smaller sampled families are more conserved"
        elif family_size_rho < 0:
            family_conclusion = "families with fewer reviewed species sequences tend to have higher conservation scores"
        else:
            family_conclusion = "families with more reviewed species sequences tend to have higher conservation scores"
        interpretation = (
            f"{direct_answer} In this {seed_gene}-centered set of {len(combined)} proteins, "
            f"{family_conclusion} (Spearman ρ = {family_size_rho:.3f}, "
            f"p = {family_size_p_value:.3f}). This is a pattern in "
            "this sample, not evidence that connectivity causes conservation. Two limits "
            f"on generalizing are: (1) proteins were selected from one seed's high-score "
            "STRING neighborhood, creating selection bias; (2) STRING links are functional "
            "associations and can be indirect or literature-supported, while conservation "
            "also depends on protein function and which species were sampled."
        )
        st.markdown("**Interpretation**")
        st.write(interpretation)


if __name__ == "__main__":
    st.set_page_config(
        page_title="Assignment 1: Conservation & Connectivity",
        page_icon="🧬",
        layout="wide",
    )
    show()


