
import streamlit as st
from Bio import Entrez
from Bio import SeqIO
from Bio.SeqUtils.ProtParam import ProteinAnalysis


# ==========================================
# PROTEIN RETRIEVAL
# ==========================================

def retrieve_data(accession):

    Entrez.email = "muhammadnasyat@graduate.utm.my"

    handle = Entrez.efetch(
        db="protein",
        id=accession,
        rettype="fasta",
        retmode="text"
    )

    record = SeqIO.read(handle, "fasta")
    handle.close()

    return record


# ==========================================
# BASIC PROTEIN ANALYSIS
# ==========================================

def get_basic_analysis(sequence):

    protein = ProteinAnalysis(str(sequence))

    length = len(sequence)
    composition = protein.count_amino_acids()
    molecular_weight = protein.molecular_weight()
    isoelectric_point = protein.isoelectric_point()

    return {
        "Sequence": length,
        "Composition": composition,
        "Molecular weight": molecular_weight,
        "Isoelectric Point": isoelectric_point
    }


# ==========================================
# LAB 1 INTERFACE
# ==========================================

def show():

    st.header("Lab 1: Protein Retrieval & Analysis")

    st.write(
        "Retrieve protein sequences from NCBI and "
        "perform basic protein analysis."
    )

    st.divider()

    # --------------------------------------
    # PROTEIN RETRIEVAL
    # --------------------------------------

    st.subheader("01 — Protein Retrieval")

    with st.container(border=True):

        protein_id = st.text_input(
            "Enter UniProt / Protein Accession ID",
            placeholder="e.g. P04637"
        )

        retrieve = st.button(
            "Retrieve Protein",
            type="primary"
        )

    if retrieve:

        if protein_id.strip() == "":
            st.warning("Please enter a protein ID.")

        else:

            try:

                with st.spinner("Retrieving protein information..."):

                    record = retrieve_data(protein_id.strip())
                    sequence = str(record.seq)

                    analysis = get_basic_analysis(sequence)

                    st.session_state["protein_sequence"] = sequence
                    st.session_state["protein_id"] = record.id
                    st.session_state["protein_description"] = record.description

                    st.session_state["protein_analysis"] = analysis

            except Exception as e:

                st.error(f"Error occurred: {e}")

    # --------------------------------------
    # DISPLAY RETRIEVED INFORMATION
    # --------------------------------------

    if "protein_analysis" in st.session_state:

        analysis = st.session_state["protein_analysis"]

        st.divider()

        st.subheader("02 — Protein Information")

        with st.container(border=True):

            st.write(
                "**Description:**",
                st.session_state["protein_description"]
            )

            st.write(
                "**Protein ID:**",
                st.session_state["protein_id"]
            )

        # ----------------------------------
        # BASIC ANALYSIS
        # ----------------------------------

        st.subheader("03 — Basic Analysis")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Sequence Length",
            f'{analysis["Sequence"]} AA'
        )

        col2.metric(
            "Molecular Weight",
            f'{analysis["Molecular weight"]:.2f} Da'
        )

        col3.metric(
            "Isoelectric Point",
            f'{analysis["Isoelectric Point"]:.2f}'
        )

        # ----------------------------------
        # FULL SEQUENCE
        # ----------------------------------

        st.subheader("04 — Full Sequence")

        with st.container(border=True):

            st.code(
                st.session_state["protein_sequence"],
                language=None
            )

        # ----------------------------------
        # AMINO ACID COMPOSITION
        # ----------------------------------

        st.subheader("05 — Amino Acid Composition")

        with st.container(border=True):

            st.bar_chart(
                analysis["Composition"],
                x_label="Amino Acid",
                y_label="Count"
            )

        # ----------------------------------
        # SEND SEQUENCE TO LAB 2
        # ----------------------------------

        st.divider()

        with st.container(border=True):

            st.subheader("Use in Lab 2")

            st.write(
                "You can use this retrieved protein sequence "
                "for pairwise sequence alignment."
            )

            if st.button(
                "Go to Lab 2",
                type="primary"
            ):

                st.session_state["current_page"] = "Lab 2"
                st.rerun()


if __name__ == "__main__":
    show()
