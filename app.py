import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import py3Dmol
import streamlit.components.v1 as components

from urllib.parse import quote
from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, rdMolDescriptors
from rdkit.Chem import AllChem

st.set_page_config(
    page_title="ChemNexa",
    page_icon="🧬",
    layout="wide"
)

# -------------------------------
# APPLICATION HEADER
# -------------------------------

st.title("🧬 ChemNexa")
st.subheader("Explore Molecules. Discover Chemistry.")

st.write(
    "An interactive cheminformatics platform "
    "for molecular exploration and analysis."
)

# -------------------------------
# MOLECULE DATABASE
# -------------------------------

organic = [
    "Methane", "Ethane", "Propane", "Butane",
    "Pentane", "Hexane", "Heptane", "Octane",
    "Ethene", "Propene", "Ethyne", "Benzene",
    "Toluene", "Xylene", "Naphthalene",
    "Anthracene", "Phenol", "Aniline",
    "Pyridine", "Pyrrole"
]

alcohols = [
    "Methanol", "Ethanol", "Propanol",
    "Butanol", "Glycerol", "Ethylene glycol"
]

acids = [
    "Formic acid", "Acetic acid", "Citric acid",
    "Lactic acid", "Oxalic acid", "Benzoic acid",
    "Salicylic acid", "Stearic acid",
    "Palmitic acid", "Oleic acid"
]

biomolecules = [
    "Glucose", "Fructose", "Sucrose",
    "Lactose", "Maltose", "Ribose",
    "Deoxyribose", "Glycine", "Alanine",
    "Valine", "Leucine", "Isoleucine",
    "Serine", "Threonine", "Cysteine",
    "Methionine", "Aspartic acid",
    "Glutamic acid", "Lysine", "Arginine",
    "Histidine", "Phenylalanine",
    "Tyrosine", "Tryptophan"
]

other_compounds = [
    "Water", "Ammonia", "Urea", "Acetone",
    "Formaldehyde", "Acetaldehyde",
    "Dimethyl sulfoxide", "Chloroform",
    "Carbon dioxide", "Hydrogen peroxide",
    "Sodium acetate", "Caffeine",
    "Theobromine", "Creatine", "Uric acid",
    "Adenine", "Guanine", "Cytosine",
    "Thymine", "Uracil", "ATP", "ADP"
]

drug_molecules = [
    "Aspirin", "Paracetamol", "Ibuprofen",
    "Naproxen", "Diclofenac", "Caffeine",
    "Amoxicillin", "Penicillin G",
    "Metformin", "Omeprazole",
    "Atorvastatin", "Simvastatin",
    "Loratadine", "Cetirizine",
    "Lidocaine", "Dopamine",
    "Serotonin", "Melatonin",
    "Chloramphenicol", "Ciprofloxacin",
    "Azithromycin", "Fluoxetine",
    "Warfarin", "Propranolol",
    "Acyclovir", "Dextromethorphan",
    "Ranitidine", "Furosemide",
    "Hydrocortisone", "Prednisone"
]

molecule_library = {
    "Organic Compounds": organic,
    "Alcohols": alcohols,
    "Organic Acids": acids,
    "Biomolecules": biomolecules,
    "Other Compounds": other_compounds,
    "Drug Molecules": drug_molecules
}

all_molecules = sorted(set(
    name
    for category in molecule_library.values()
    for name in category
))

# -------------------------------
# PUBCHEM FETCH
# -------------------------------

@st.cache_data(ttl=3600)
def get_molecule(name):

    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
        f"compound/name/{quote(name)}/property/"
        "CanonicalSMILES,MolecularFormula,"
        "MolecularWeight,ExactMass/JSON"
    )

    response = requests.get(url, timeout=20)

    if response.status_code != 200:
        return None

    data = response.json()

    props = data["PropertyTable"]["Properties"][0]

    smiles = (
        props.get("ConnectivitySMILES")
        or props.get("CanonicalSMILES")
    )

    if not smiles:
        return None

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    return smiles

# -------------------------------
# MOLECULAR ANALYSIS
# -------------------------------

def analyze_molecule(mol):

    return {
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "Molecular Weight": round(
            Descriptors.MolWt(mol), 3
        ),
        "Exact Mass": round(
            Descriptors.ExactMolWt(mol), 3
        ),
        "LogP": round(
            Descriptors.MolLogP(mol), 3
        ),
        "TPSA": round(
            Descriptors.TPSA(mol), 3
        ),
        "H-Bond Donors": Descriptors.NumHDonors(mol),
        "H-Bond Acceptors": Descriptors.NumHAcceptors(mol),
        "Rotatable Bonds": Descriptors.NumRotatableBonds(mol),
        "Ring Count": rdMolDescriptors.CalcNumRings(mol),
        "Atom Count": mol.GetNumAtoms(),
        "Bond Count": mol.GetNumBonds()
    }

# -------------------------------
# 3D VISUALIZATION
# -------------------------------

def show_3d(mol):

    molecule = Chem.AddHs(mol)

    result = AllChem.EmbedMolecule(
        molecule,
        randomSeed=42
    )

    if result != 0:
        st.warning("3D structure could not be generated.")
        return

    AllChem.MMFFOptimizeMolecule(molecule)

    mol_block = Chem.MolToMolBlock(molecule)

    viewer = py3Dmol.view(
        width=700,
        height=450
    )

    viewer.addModel(mol_block, "sdf")

    viewer.setStyle({
        "stick": {},
        "sphere": {"scale": 0.25}
    })

    viewer.setBackgroundColor("white")
    viewer.zoomTo()

    components.html(
        viewer._make_html(),
        height=470
    )

# -------------------------------
# SIDEBAR
# -------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Molecule Library",
        "Drug Chemistry",
        "2D Structure",
        "3D Explorer",
        "Molecular Properties",
        "SMILES Explorer",
        "Molecule Comparison",
        "About"
    ]
)

# -------------------------------
# HOME
# -------------------------------

if page == "Home":

    st.header("Welcome to ChemNexa")

    c1, c2, c3 = st.columns(3)

    c1.metric("Molecule Entries", "100+")
    c2.metric("Drug Molecules", "30+")
    c3.metric("Visualization", "2D + 3D")

    st.write("""
    ChemNexa is an educational cheminformatics
    application for exploring chemical compounds.

    Explore structures, molecular properties,
    chemical information and molecular comparisons.
    """)

    st.info("Select a section from the sidebar.")

# -------------------------------
# MOLECULE LIBRARY
# -------------------------------

elif page == "Molecule Library":

    st.header("Molecule Library")

    category = st.selectbox(
        "Select Category",
        list(molecule_library.keys())
    )

    search = st.text_input("Search Molecule")

    names = molecule_library[category]

    filtered = [
        name for name in names
        if search.lower() in name.lower()
    ]

    st.write(f"Available entries: {len(filtered)}")

    if filtered:

        selected = st.selectbox(
            "Choose Molecule",
            filtered
        )

        smiles = get_molecule(selected)

        if smiles:

            mol = Chem.MolFromSmiles(smiles)

            st.subheader(selected)

            st.write("SMILES:", smiles)

            st.image(
                Draw.MolToImage(
                    mol,
                    size=(500, 400)
                )
            )

            st.json(analyze_molecule(mol))

        else:
            st.warning(
                "Molecule information is unavailable "
                "from PubChem."
            )

# -------------------------------
# DRUG CHEMISTRY
# -------------------------------

elif page == "Drug Chemistry":

    st.header("Drug Molecule Explorer")

    selected = st.selectbox(
        "Select Drug Molecule",
        drug_molecules
    )

    smiles = get_molecule(selected)

    if smiles:

        mol = Chem.MolFromSmiles(smiles)

        st.write("Molecule:", selected)

        st.write("SMILES:", smiles)

        st.image(Draw.MolToImage(mol))

        st.json(analyze_molecule(mol))

    else:
        st.warning("Molecule information unavailable.")

    st.caption(
        "Educational molecular information only. "
        "Not medical advice."
    )

# -------------------------------
# 2D STRUCTURE
# -------------------------------

elif page == "2D Structure":

    st.header("2D Molecular Structure")

    smiles = st.text_input(
        "Enter SMILES",
        "CCO"
    )

    mol = Chem.MolFromSmiles(smiles)

    if mol:

        st.success("Valid molecular structure")

        st.image(
            Draw.MolToImage(
                mol,
                size=(600, 450)
            )
        )

    else:
        st.error("Invalid SMILES")

# -------------------------------
# 3D EXPLORER
# -------------------------------

elif page == "3D Explorer":

    st.header("Interactive 3D Explorer")

    smiles = st.text_input(
        "Enter SMILES",
        "CCO"
    )

    mol = Chem.MolFromSmiles(smiles)

    if mol:

        show_3d(mol)

    else:
        st.error("Invalid SMILES")

# -------------------------------
# MOLECULAR PROPERTIES
# -------------------------------

elif page == "Molecular Properties":

    st.header("Molecular Properties")

    selected = st.selectbox(
        "Select Molecule",
        all_molecules
    )

    smiles = get_molecule(selected)

    if smiles:

        mol = Chem.MolFromSmiles(smiles)

        st.subheader(selected)

        st.json(analyze_molecule(mol))

    else:
        st.warning("Unable to retrieve molecule.")

# -------------------------------
# SMILES EXPLORER
# -------------------------------

elif page == "SMILES Explorer":

    st.header("SMILES Validation")

    smiles = st.text_input(
        "Enter SMILES",
        "CCO"
    )

    mol = Chem.MolFromSmiles(smiles)

    if mol:

        st.success("Valid SMILES")

        st.write(
            "Molecular Formula:",
            rdMolDescriptors.CalcMolFormula(mol)
        )

        st.image(Draw.MolToImage(mol))

    else:
        st.error("Invalid SMILES")

# -------------------------------
# COMPARISON
# -------------------------------

elif page == "Molecule Comparison":

    st.header("Compare Molecules")

    col1, col2 = st.columns(2)

    with col1:
        first = st.selectbox(
            "First Molecule",
            all_molecules
        )

    with col2:
        second = st.selectbox(
            "Second Molecule",
            all_molecules,
            index=1
        )

    if first == second:

        st.warning("Select two different molecules.")

    else:

        results = []

        for name in [first, second]:

            smiles = get_molecule(name)

            if smiles:

                mol = Chem.MolFromSmiles(smiles)

                properties = analyze_molecule(mol)

                properties["Molecule"] = name

                results.append(properties)

        if len(results) == 2:

            df = pd.DataFrame(results)

            st.dataframe(
                df,
                use_container_width=True
            )

            fig = px.bar(
                df,
                x="Molecule",
                y="Molecular Weight",
                color="Molecule",
                title="Molecular Weight Comparison"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

# -------------------------------
# ABOUT
# -------------------------------

elif page == "About":

    st.header("About ChemNexa")

    st.write("""
    ChemNexa is an interactive cheminformatics
    platform developed for educational purposes.

    Technologies:
    - Python
    - Streamlit
    - RDKit
    - PubChem PUG REST API
    - Plotly
    - py3Dmol
    """)

    st.write("Project Name: ChemNexa")
    st.write("Domain: Computational Chemistry")
    st.write("Application: Molecular Explorer")