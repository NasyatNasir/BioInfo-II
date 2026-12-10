
import streamlit as st
import lab1
import lab2
import assignment1


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Bioinformatics Laboratory",
    page_icon="🧬",
    layout="wide"
)


# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("Muhammad Nasyat")
st.caption("Bioinformatics Laboratory")

st.divider()


# ==========================================
# SESSION STATE
# ==========================================

if "current_page" not in st.session_state:
    st.session_state.current_page = "Lab 1"


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Bioinformatics Lab")
st.sidebar.caption("Laboratory Navigation")

st.sidebar.divider()


# Lab 1 button
if st.sidebar.button(
    "Lab 1: Protein Retrieval & Analysis",
    use_container_width=True
):
    st.session_state.current_page = "Lab 1"


# Lab 2 button
if st.sidebar.button(
    "Lab 2: Pairwise Sequence Alignment",
    use_container_width=True
):
    st.session_state.current_page = "Lab 2"


# Assignment 1 button
if st.sidebar.button(
    "Assignment 1: Conservation & Connectivity",
    use_container_width=True
):
    st.session_state.current_page = "Assignment 1"
    


# ==========================================
# PAGE ROUTING
# ==========================================

if st.session_state.current_page == "Lab 1":

    lab1.show()

elif st.session_state.current_page == "Lab 2":

    lab2.show()

elif st.session_state.current_page == "Assignment 1":

    assignment1.show()

# ==========================================
# PERSISTENT INPUT STORAGE
# ==========================================

def save_widget(widget_key, saved_key):
    st.session_state[saved_key] = st.session_state[widget_key]


def restore_widget(widget_key, saved_key, default):
    if widget_key not in st.session_state:
        st.session_state[widget_key] = st.session_state.get(
            saved_key, default
        )


# ==========================================
# FASTA UPLOAD STORAGE
# ==========================================

def save_fasta(widget_key, saved_key, name_key):
    uploaded_file = st.session_state.get(widget_key)

    if uploaded_file is not None:
        st.session_state[saved_key] = uploaded_file.getvalue().decode("utf-8")
        st.session_state[name_key] = uploaded_file.name


# ==========================================
# SEQUENCE INPUT
# ==========================================

def get_sequence_input(label, key):
    source_key = f"{key}_source"
    manual_key = f"{key}_manual"
    saved_source = f"{key}_saved_source"
    saved_manual = f"{key}_saved_manual"
    saved_fasta = f"{key}_saved_fasta"
    saved_filename = f"{key}_saved_filename"

    restore_widget(source_key, saved_source, "Manual Input")
    restore_widget(manual_key, saved_manual, "")

    with st.container(border=True):
        st.markdown(f"**{label}**")

        source = st.selectbox(
            "Select sequence source",
            [
                "Manual Input",
                "FASTA Upload",
                "Lab 1 Retrieved Sequence"
            ],
            key=source_key,
            on_change=save_widget,
            args=(source_key, saved_source)
        )

        sequence = None

        if source == "Manual Input":
            sequence = st.text_area(
                "Enter sequence",
                placeholder="Enter DNA or protein sequence...",
                height=120,
                key=manual_key,
                on_change=save_widget,
                args=(manual_key, saved_manual)
            )

        elif source == "FASTA Upload":
            st.file_uploader(
                "Upload FASTA file",
                type=["fasta", "fa", "txt"],
                key=f"{key}_upload",
                on_change=save_fasta,
                args=(
                    f"{key}_upload",
                    saved_fasta,
                    saved_filename
                )
            )

            fasta_content = st.session_state.get(saved_fasta)

            if fasta_content:
                try:
                    record = SeqIO.read(
                        io.StringIO(fasta_content),
                        "fasta"
                    )
                    sequence = str(record.seq)

                    st.success(f"Loaded FASTA: {record.id}")
                    st.caption(
                        f'File: {st.session_state.get(saved_filename, "Uploaded file")}'
                    )
                except Exception as error:
                    st.error(f"Unable to read FASTA file: {error}")

        elif source == "Lab 1 Retrieved Sequence":
            saved_protein_key = f"{key}_saved_lab1_sequence"
            saved_protein_id = f"{key}_saved_lab1_id"

            # Save a snapshot the first time this source is selected.
            if saved_protein_key not in st.session_state:
                if "protein_sequence" in st.session_state:
                    st.session_state[saved_protein_key] = (
                        st.session_state["protein_sequence"]
                    )
                    st.session_state[saved_protein_id] = (
                        st.session_state.get("protein_id", "Unknown ID")
                    )

            if saved_protein_key in st.session_state:
                sequence = st.session_state[saved_protein_key]
                st.success("Protein sequence saved from Lab 1.")
                st.caption(
                    f'Protein ID: {st.session_state.get(saved_protein_id, "Unknown ID")}'
                )
                st.code(sequence, language=None)
            else:
                st.warning(
                    "No protein sequence available. "
                    "Please retrieve a protein in Lab 1 first."
                )

    if sequence is not None:
        sequence = "".join(str(sequence).split()).upper()

    return sequence, source


# ==========================================
# GLOBAL ALIGNMENT — NEEDLEMAN-WUNSCH
# ==========================================

def needleman_wunsch(seq1, seq2, match, mismatch, gap):
    rows = len(seq1) + 1
    cols = len(seq2) + 1

    matrix = [[0] * cols for _ in range(rows)]
    traceback = [[None] * cols for _ in range(rows)]

    for i in range(1, rows):
        matrix[i][0] = matrix[i - 1][0] + gap
        traceback[i][0] = "up"

    for j in range(1, cols):
        matrix[0][j] = matrix[0][j - 1] + gap
        traceback[0][j] = "left"

    for i in range(1, rows):
        for j in range(1, cols):
            diagonal = matrix[i - 1][j - 1] + (
                match if seq1[i - 1] == seq2[j - 1] else mismatch
            )
            up = matrix[i - 1][j] + gap
            left = matrix[i][j - 1] + gap

            best = max(diagonal, up, left)
            matrix[i][j] = best

            # Deterministic tie-breaking: diagonal, then up, then left.
            if best == diagonal:
                traceback[i][j] = "diagonal"
            elif best == up:
                traceback[i][j] = "up"
            else:
                traceback[i][j] = "left"

    aligned1 = []
    aligned2 = []
    i, j = len(seq1), len(seq2)
    traceback_path = [(i, j)]

    while i > 0 or j > 0:
        direction = traceback[i][j]

        if direction == "diagonal":
            aligned1.append(seq1[i - 1])
            aligned2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif direction == "up":
            aligned1.append(seq1[i - 1])
            aligned2.append("-")
            i -= 1
        elif direction == "left":
            aligned1.append("-")
            aligned2.append(seq2[j - 1])
            j -= 1
        else:
            break

        traceback_path.append((i, j))

    return {
        "aligned1": "".join(reversed(aligned1)),
        "aligned2": "".join(reversed(aligned2)),
        "score": matrix[-1][-1],
        "matrix": matrix,
        "traceback_path": traceback_path
    }


# ==========================================
# LOCAL ALIGNMENT — SMITH-WATERMAN
# ==========================================

def smith_waterman(seq1, seq2, match, mismatch, gap):
    rows = len(seq1) + 1
    cols = len(seq2) + 1

    matrix = [[0] * cols for _ in range(rows)]
    traceback = [[None] * cols for _ in range(rows)]

    best_score = 0
    best_position = (0, 0)

    for i in range(1, rows):
        for j in range(1, cols):
            diagonal = matrix[i - 1][j - 1] + (
                match if seq1[i - 1] == seq2[j - 1] else mismatch
            )
            up = matrix[i - 1][j] + gap
            left = matrix[i][j - 1] + gap

            best = max(0, diagonal, up, left)
            matrix[i][j] = best

            if best == 0:
                traceback[i][j] = None
            elif best == diagonal:
                traceback[i][j] = "diagonal"
            elif best == up:
                traceback[i][j] = "up"
            else:
                traceback[i][j] = "left"

            if best > best_score:
                best_score = best
                best_position = (i, j)

    aligned1 = []
    aligned2 = []
    i, j = best_position
    traceback_path = [(i, j)]

    while i > 0 and j > 0 and matrix[i][j] > 0:
        direction = traceback[i][j]

        if direction == "diagonal":
            aligned1.append(seq1[i - 1])
            aligned2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif direction == "up":
            aligned1.append(seq1[i - 1])
            aligned2.append("-")
            i -= 1
        elif direction == "left":
            aligned1.append("-")
            aligned2.append(seq2[j - 1])
            j -= 1
        else:
            break

        traceback_path.append((i, j))

    return {
        "aligned1": "".join(reversed(aligned1)),
        "aligned2": "".join(reversed(aligned2)),
        "score": best_score,
        "matrix": matrix,
        "traceback_path": traceback_path
    }


# ==========================================
# ALIGNMENT RESULT DISPLAY
# ==========================================

def display_alignment(result, seq1, seq2):
    aligned1 = result["aligned1"]
    aligned2 = result["aligned2"]

    match_line = "".join(
        "|" if a == b else " " for a, b in zip(aligned1, aligned2)
    )

    matches = sum(
        1 for a, b in zip(aligned1, aligned2)
        if a == b and a != "-"
    )
    alignment_length = len(aligned1)
    identity = (
        (matches / alignment_length) * 100
        if alignment_length else 0
    )

    st.subheader("05 — Alignment Results")

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)
        col1.metric("Alignment Score", f'{result["score"]:g}')
        col2.metric("Identical Positions", f"{matches}")
        col3.metric("Sequence Identity", f"{identity:.2f}%")

        st.markdown("**Aligned Sequences**")
        st.code(
            f"Sequence 1: {aligned1}\n"
            f"             {match_line}\n"
            f"Sequence 2: {aligned2}",
            language=None
        )

    st.subheader("06 — Scoring Matrix")

    # Include the position in each label. Protein/DNA sequences often
    # contain repeated residues, so residue-only labels are not unique.
    row_labels = ["0 (-)"] + [
        f"{position} ({residue})"
        for position, residue in enumerate(seq1, start=1)
    ]
    column_labels = ["0 (-)"] + [
        f"{position} ({residue})"
        for position, residue in enumerate(seq2, start=1)
    ]

    matrix_df = pd.DataFrame(
        result["matrix"],
        index=row_labels,
        columns=column_labels
    )
    matrix_df.index.name = "Seq 1 / Seq 2"

    # Convert traceback coordinates into a set for quick cell lookup.
    path_cells = set(result.get("traceback_path", []))

    def highlight_traceback(data):
        styles = pd.DataFrame(
            "", index=data.index, columns=data.columns
        )
        for row_position, column_position in path_cells:
            if row_position < len(styles.index) and column_position < len(styles.columns):
                styles.iloc[row_position, column_position] = (
                    "background-color: #b7e4c7; color: #123524; font-weight: bold"
                )
        return styles

    st.caption(
        "Green cells show the traceback path. The path is followed "
        "from the final cell to the starting cell (global), or from "
        "the highest-scoring cell back to zero (local)."
    )

    styled_matrix = matrix_df.style.apply(
        highlight_traceback, axis=None
    )

    st.dataframe(
        styled_matrix,
        use_container_width=True,
        height=500
    )


# ==========================================
# LAB 2 INTERFACE
# ==========================================

def show():
    st.header("Lab 2: Pairwise Sequence Alignment")
    st.write(
        "Perform global and local pairwise sequence alignment "
        "using dynamic programming."
    )
    st.divider()

    st.subheader("01 — Alignment Configuration")

    restore_widget(
        "alignment_algorithm_input",
        "saved_algorithm",
        "Global Alignment (Needleman-Wunsch)"
    )

    with st.container(border=True):
        algorithm = st.selectbox(
            "Alignment Algorithm",
            [
                "Global Alignment (Needleman-Wunsch)",
                "Local Alignment (Smith-Waterman)"
            ],
            key="alignment_algorithm_input",
            on_change=save_widget,
            args=("alignment_algorithm_input", "saved_algorithm")
        )

    st.subheader("02 — Sequence Input")

    col1, col2 = st.columns(2)

    with col1:
        sequence1, source1 = get_sequence_input("Sequence 1", "sequence1")

    with col2:
        sequence2, source2 = get_sequence_input("Sequence 2", "sequence2")

    st.subheader("03 — Scoring Parameters")

    restore_widget("alignment_match_input", "saved_match", 2)
    restore_widget("alignment_mismatch_input", "saved_mismatch", -1)
    restore_widget("alignment_gap_input", "saved_gap", -2)

    with st.container(border=True):
        col1, col2, col3 = st.columns(3)

        with col1:
            match = st.number_input(
                "Match Score",
                key="alignment_match_input",
                on_change=save_widget,
                args=("alignment_match_input", "saved_match")
            )

        with col2:
            mismatch = st.number_input(
                "Mismatch Penalty",
                key="alignment_mismatch_input",
                on_change=save_widget,
                args=("alignment_mismatch_input", "saved_mismatch")
            )

        with col3:
            gap = st.number_input(
                "Gap Penalty",
                key="alignment_gap_input",
                on_change=save_widget,
                args=("alignment_gap_input", "saved_gap")
            )

    st.divider()

    # One button now validates the inputs AND runs the selected algorithm.
    if st.button(
        "Run Alignment",
        type="primary",
        use_container_width=True,
        key="run_alignment_button"
    ):
        id1 = st.session_state.get("sequence1_saved_lab1_id")
        id2 = st.session_state.get("sequence2_saved_lab1_id")

        same_lab1_protein = (
            source1 == "Lab 1 Retrieved Sequence"
            and source2 == "Lab 1 Retrieved Sequence"
            and id1 is not None
            and id2 is not None
            and id1 == id2
        )

        if not sequence1 or not sequence2:
            st.session_state.pop("alignment_result", None)
            st.error("Please provide both sequences.")

        elif same_lab1_protein:
            st.session_state.pop("alignment_result", None)
            st.error(
                "Both inputs contain the same Lab 1 protein. "
                "Please select two different proteins."
            )

        else:
            st.session_state["alignment_sequence1"] = sequence1
            st.session_state["alignment_sequence2"] = sequence2
            st.session_state["prepared_algorithm"] = algorithm
            st.session_state["prepared_match"] = match
            st.session_state["prepared_mismatch"] = mismatch
            st.session_state["prepared_gap"] = gap

            with st.spinner("Calculating sequence alignment..."):
                if algorithm == "Global Alignment (Needleman-Wunsch)":
                    result = needleman_wunsch(
                        sequence1, sequence2, match, mismatch, gap
                    )
                else:
                    result = smith_waterman(
                        sequence1, sequence2, match, mismatch, gap
                    )

                st.session_state["alignment_result"] = result

            st.success("Sequence alignment completed!")

    # Display the most recently calculated result.
    if "alignment_result" in st.session_state:
        st.subheader("04 — Prepared Sequences")

        col1, col2 = st.columns(2)

        with col1:
            with st.container(border=True):
                st.markdown("**Sequence 1**")
                st.metric(
                    "Sequence Length",
                    f'{len(st.session_state["alignment_sequence1"])} residues'
                )
                st.code(
                    st.session_state["alignment_sequence1"],
                    language=None
                )

        with col2:
            with st.container(border=True):
                st.markdown("**Sequence 2**")
                st.metric(
                    "Sequence Length",
                    f'{len(st.session_state["alignment_sequence2"])} residues'
                )
                st.code(
                    st.session_state["alignment_sequence2"],
                    language=None
                )

        st.caption(
            f'Algorithm: {st.session_state["prepared_algorithm"]} '
            f'| Match: {st.session_state["prepared_match"]:g} '
            f'| Mismatch: {st.session_state["prepared_mismatch"]:g} '
            f'| Gap: {st.session_state["prepared_gap"]:g}'
        )

        display_alignment(
            st.session_state["alignment_result"],
            st.session_state["alignment_sequence1"],
            st.session_state["alignment_sequence2"]
        )
