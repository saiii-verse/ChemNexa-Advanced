import streamlit as st
import pandas as pd
import requests
import plotly.express as px
import streamlit.components.v1 as components

from urllib.parse import quote
from rdkit import Chem
from rdkit.Chem import (
    Draw, Descriptors, rdMolDescriptors, AllChem
)

# -------------------------------
# PAGE CONFIGURATION
# -------------------------------

st.set_page_config(
    page_title="ChemNexa | Molecular Explorer",
    page_icon="🧬",
    layout="wide"
)

# -------------------------------
# ANIMATED DESIGN
# -------------------------------

st.markdown("""
<style>

@import url(
'https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Poppins:wght@300;400;500;600&family=JetBrains+Mono&display=swap'
);

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background: linear-gradient(
        -45deg,
        #071b33,
        #102d48,
        #153c50,
        #10233e
    );

    background-size: 400% 400%;
    animation: gradientMove 14s ease infinite;
}

@keyframes gradientMove {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #72e7ef !important;
}

p, label {
    color: #e0edf5 !important;
}

.hero {
    text-align: center;
    padding: 35px 15px;
    border: 1px solid #4ddde5;
    border-radius: 20px;
    background: rgba(20, 65, 90, 0.55);
    animation: glow 3s infinite alternate;
}

@keyframes glow {
    from {
        box-shadow: 0 0 8px #39cbd8;
    }
    to {
        box-shadow: 0 0 25px #39cbd8;
    }
}

.hero h1 {
    font-size: 55px;
    letter-spacing: 4px;
}

.hero p {
    font-size: 17px;
}

.card {
    background: rgba(25, 75, 100, 0.65);
    border: 1px solid #55cbd5;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 15px;
    transition: 0.3s;
}

.card:hover {
    transform: translateY(-6px);
    box-shadow: 0 0 18px #36cbd5;
}

.atom {
    position: fixed;
    font-size: 35px;
    color: #63e6ee;
    opacity: 0.25;
    animation: float 8s infinite ease-in-out;
    pointer-events: none;
    z-index: 0;
}

@keyframes float {
    0% {transform: translateY(0px) rotate(0deg);}
    50% {transform: translateY(-35px) rotate(180deg);}
    100% {transform: translateY(0px) rotate(360deg);}
}

code {
    font-family: 'JetBrains Mono', monospace !important;
}

button {
    border-radius: 10px !important;
}

</style>

<div class="atom" style="top:15%;left:5%;">⚛</div>
<div class="atom" style="top:65%;left:90%;">🧬</div>
<div class="atom" style="top:85%;left:15%;">⚛</div>

""", unsafe_allow_html=True)

# -------------------------------
# MOLECULE DATABASE
# -------------------------------

categories = {

"Organic Compounds": [
"Methane", "Ethane", "Propane", "Butane",
"Pentane", "Hexane", "Heptane", "Octane",
"Ethene", "Propene", "Ethyne", "Benzene",
"Toluene", "Xylene", "Naphthalene",
"Anthracene", "Phenol", "Aniline",
"Pyridine", "Pyrrole"
],

"Alcohols": [
"Methanol", "Ethanol", "Propanol",
"Butanol", "Glycerol", "Ethylene glycol"
],

"Organic Acids": [
"Formic acid", "Acetic acid", "Citric acid",
"Lactic acid", "Oxalic acid", "Benzoic acid",
"Salicylic acid", "Stearic acid",
"Palmitic acid", "Oleic acid"
],

"Biomolecules": [
"Glucose", "Fructose", "Sucrose",
"Lactose", "Maltose", "Ribose",
"Deoxyribose", "Glycine", "Alanine",
"Valine", "Leucine", "Isoleucine",
"Serine", "Threonine", "Cysteine",
"Methionine", "Aspartic acid",
"Glutamic acid", "Lysine", "Arginine",
"Histidine", "Phenylalanine",
"Tyrosine", "Tryptophan"
],

"Other Compounds": [
"Water", "Ammonia", "Urea", "Acetone",
"Formaldehyde", "Acetaldehyde",
"Dimethyl sulfoxide", "Chloroform",
"Carbon dioxide", "Hydrogen peroxide",
"Sodium acetate", "Caffeine",
"Theobromine", "Creatine", "Uric acid",
"Adenine", "Guanine", "Cytosine",
"Thymine", "Uracil", "ATP", "ADP"
],

"Drug Molecules": [
"Aspirin", "Paracetamol", "Ibuprofen",
"Naproxen", "Diclofenac", "Amoxicillin",
"Penicillin G", "Metformin", "Omeprazole",
"Atorvastatin", "Simvastatin",
"Loratadine", "Cetirizine", "Lidocaine",
"Dopamine", "Serotonin", "Melatonin",
"Chloramphenicol", "Ciprofloxacin",
"Azithromycin", "Fluoxetine", "Warfarin",
"Propranolol", "Acyclovir",
"Dextromethorphan", "Furosemide",
"Hydrocortisone", "Prednisone",
"Codeine", "Theophylline"
]

}

all_molecules = sorted(set(
    molecule
    for group in categories.values()
    for molecule in group
))

# -------------------------------
# PUBCHEM DATA
# -------------------------------

@st.cache_data(ttl=3600)
def fetch_molecule(name):

    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/"
        f"compound/name/{quote(name)}/property/"
        "ConnectivitySMILES,MolecularFormula,"
        "MolecularWeight,ExactMass/JSON"
    )

    try:
        response = requests.get(url, timeout=20)

        if response.status_code != 200:
            return None

        data = response.json()

        props = data["PropertyTable"]["Properties"][0]

        smiles = props.get("ConnectivitySMILES")

        if not smiles:
            return None

        return smiles

    except Exception:
        return None

# -------------------------------
# MOLECULAR PROPERTIES
# -------------------------------

def get_properties(mol):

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
        "Atoms": mol.GetNumAtoms(),
        "Bonds": mol.GetNumBonds()
    }

# -------------------------------
# 3D MOLECULAR VIEWER
# -------------------------------

def display_3d(mol):

    molecule = Chem.AddHs(mol)

    result = AllChem.EmbedMolecule(
        molecule,
        randomSeed=42
    )

    if result != 0:
        st.warning("3D generation failed.")
        return

    AllChem.MMFFOptimizeMolecule(molecule)

    block = Chem.MolToMolBlock(molecule)

    html = """
    <html>
    <head>
    <script src="https://3Dmol.org/build/3Dmol-min.js">
    </script>
    </head>

    <body>

    <div id="viewer"
    style="width:100%;height:430px;position:relative;">
    </div>

    <script>

    let viewer = $3Dmol.createViewer(
        document.getElementById("viewer"),
        {backgroundColor:"white"}
    );

    let data = `""" + block + """`;

    viewer.addModel(data, "sdf");

    viewer.setStyle({}, {
        stick:{},
        sphere:{scale:0.25}
    });

    viewer.zoomTo();
    viewer.spin("y",1);

    viewer.render();

    </script>
    </body>
    </html>
    """

    components.html(html, height=450)

# -------------------------------
# SIDEBAR
# -------------------------------

st.sidebar.title("🧬 ChemNexa")

page = st.sidebar.radio(
    "Explore",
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
# HOME PAGE
# -------------------------------

if page == "Home":

    st.markdown("""
    <div class="hero">

    <h1>CHEMNEXA</h1>

    <p>
    Explore Molecules. Discover Chemistry.
    </p>

    <p>
    An Interactive Molecular Exploration Platform
    </p>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    c1, c2, c3 = st.columns(3)

    c1.metric("Molecule Entries", "100+")
    c2.metric("Drug Entries", "30+")
    c3.metric("Visualization", "2D + 3D")

    st.markdown("### Explore Chemistry")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="card">
        <h3>🧬 Molecular Explorer</h3>
        Explore chemical structures and molecules.
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="card">
        <h3>⚛ Molecular Analysis</h3>
        Discover molecular properties and descriptors.
        </div>
        """, unsafe_allow_html=True)

    st.info("Choose a section from the sidebar to begin.")

# -------------------------------
# MOLECULE LIBRARY
# -------------------------------

elif page == "Molecule Library":

    st.header("Molecule Library")

    category = st.selectbox(
        "Choose Category",
        list(categories.keys())
    )

    search = st.text_input("Search Molecule")

    filtered = [
        name for name in categories[category]
        if search.lower() in name.lower()
    ]

    if filtered:

        selected = st.selectbox(
            "Select Molecule",
            filtered
        )

        smiles = fetch_molecule(selected)

        if smiles:

            mol = Chem.MolFromSmiles(smiles)

            st.subheader(selected)

            st.write("SMILES:", smiles)

            st.image(
                Draw.MolToImage(mol, size=(500, 400))
            )

            st.json(get_properties(mol))

        else:
            st.warning("Molecule data unavailable.")

    else:
        st.warning("No matching molecule.")

# -------------------------------
# DRUG CHEMISTRY
# -------------------------------

elif page == "Drug Chemistry":

    st.header("Drug Molecule Explorer")

    selected = st.selectbox(
        "Select Drug Molecule",
        categories["Drug Molecules"]
    )

    smiles = fetch_molecule(selected)

    if smiles:

        mol = Chem.MolFromSmiles(smiles)

        st.write("Molecule:", selected)

        st.write("SMILES:", smiles)

        st.image(Draw.MolToImage(mol))

        st.json(get_properties(mol))

    else:
        st.warning("Molecule data unavailable.")

    st.caption("Educational molecular information only.")

# -------------------------------
# 2D STRUCTURE
# -------------------------------

elif page == "2D Structure":

    st.header("2D Structure Viewer")

    smiles = st.text_input("Enter SMILES", "CCO")

    mol = Chem.MolFromSmiles(smiles)

    if mol:

        st.success("Valid SMILES")

        st.image(
            Draw.MolToImage(mol, size=(600, 450))
        )

        st.json(get_properties(mol))

    else:
        st.error("Invalid SMILES")

# -------------------------------
# 3D EXPLORER
# -------------------------------

elif page == "3D Explorer":

    st.header("Interactive 3D Molecular Explorer")

    smiles = st.text_input("Enter SMILES", "CCO")

    mol = Chem.MolFromSmiles(smiles)

    if mol:
        display_3d(mol)
    else:
        st.error("Invalid SMILES")

# -------------------------------
# PROPERTIES
# -------------------------------

elif page == "Molecular Properties":

    st.header("Molecular Property Analysis")

    selected = st.selectbox(
        "Select Molecule",
        all_molecules
    )

    smiles = fetch_molecule(selected)

    if smiles:

        mol = Chem.MolFromSmiles(smiles)

        st.subheader(selected)

        st.json(get_properties(mol))

    else:
        st.warning("Data unavailable.")

# -------------------------------
# SMILES EXPLORER
# -------------------------------

elif page == "SMILES Explorer":

    st.header("SMILES Explorer")

    smiles = st.text_input(
        "Enter Molecular SMILES",
        "CCO"
    )

    mol = Chem.MolFromSmiles(smiles)

    if mol:

        st.success("Molecule validated!")

        st.image(Draw.MolToImage(mol))

        st.json(get_properties(mol))

    else:
        st.error("Invalid SMILES")

# -------------------------------
# MOLECULE COMPARISON
# -------------------------------

elif page == "Molecule Comparison":

    st.header("Molecular Comparison")

    c1, c2 = st.columns(2)

    with c1:
        first = st.selectbox(
            "First Molecule",
            all_molecules
        )

    with c2:
        second = st.selectbox(
            "Second Molecule",
            all_molecules,
            index=1
        )

    if first != second:

        results = []

        for name in [first, second]:

            smiles = fetch_molecule(name)

            if smiles:

                mol = Chem.MolFromSmiles(smiles)

                result = get_properties(mol)

                result["Molecule"] = name

                results.append(result)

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

    else:
        st.warning("Choose two different molecules.")

# -------------------------------
# ABOUT
# -------------------------------

elif page == "About":

    st.header("About ChemNexa")

    st.write("""
    ChemNexa is an interactive computational
    chemistry learning platform.

    It helps users explore chemical compounds,
    molecular structures and chemical properties.
    """)

    st.write("Application: ChemNexa")
    st.write("Domain: Computational Chemistry")
    st.write("Platform: Streamlit")

    st.success("Explore Molecules. Discover Chemistry.")