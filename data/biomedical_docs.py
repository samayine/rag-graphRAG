"""
Biomedical Dataset
------------------
A small collection of biomedical text snippets covering diseases, drugs,
genes, and biological processes. Used as the document store for the RAG pipeline.
"""

DOCUMENTS = [
    # Diabetes
    "Type 2 diabetes mellitus is a metabolic disorder characterized by insulin resistance "
    "and relative insulin deficiency. It is strongly associated with obesity, physical "
    "inactivity, and genetic predisposition.",

    "Metformin is a first-line drug for treating type 2 diabetes. It works by reducing "
    "hepatic glucose production and improving insulin sensitivity in peripheral tissues.",

    "The HbA1c test measures average blood glucose levels over the past 2-3 months. "
    "An HbA1c level above 6.5% is used to diagnose diabetes mellitus.",

    "Insulin resistance occurs when cells in the liver, muscle, and fat do not respond "
    "well to insulin, causing the pancreas to make more insulin to help glucose enter cells.",

    # Cancer
    "BRCA1 and BRCA2 are tumor suppressor genes. Mutations in these genes significantly "
    "increase the risk of developing breast cancer and ovarian cancer.",

    "Immunotherapy has revolutionized cancer treatment by harnessing the immune system. "
    "Checkpoint inhibitors like pembrolizumab block the PD-1 receptor, restoring T-cell "
    "activity against tumors.",

    "TP53 is the most frequently mutated gene in human cancers. The p53 protein it encodes "
    "acts as a guardian of the genome by triggering apoptosis or cell cycle arrest in "
    "response to DNA damage.",

    "Chemotherapy uses cytotoxic drugs to kill rapidly dividing cancer cells. Common side "
    "effects include nausea, hair loss, and immunosuppression due to damage to healthy "
    "fast-dividing cells.",

"Breast cancer caused by BRCA1 mutations is commonly treated with "
"chemotherapy, targeted therapy, and increasingly immunotherapy. "
"PARP inhibitors are specifically effective against BRCA1-deficient tumors.",

    # Cardiovascular
    "Atherosclerosis is the buildup of plaques made of fat, cholesterol, and calcium inside "
    "artery walls. It is a major cause of heart attack and stroke.",

    "Statins such as atorvastatin lower LDL cholesterol by inhibiting HMG-CoA reductase, "
    "the enzyme responsible for cholesterol synthesis in the liver.",

    "Hypertension, or high blood pressure, is defined as a sustained reading above "
    "130/80 mmHg. It is a leading risk factor for heart disease, stroke, and kidney failure.",

    "ACE inhibitors block the angiotensin-converting enzyme, reducing the production of "
    "angiotensin II and thereby lowering blood pressure. They are commonly used to treat "
    "hypertension and heart failure.",

    # Infectious Diseases
    "SARS-CoV-2 is the coronavirus that causes COVID-19. It binds to the ACE2 receptor on "
    "human cells via its spike protein to gain cellular entry.",

    "mRNA vaccines, such as those developed for COVID-19 by Pfizer-BioNTech and Moderna, "
    "instruct cells to produce a viral antigen that trains the immune system to recognize "
    "and fight the virus.",

    "Antibiotic resistance occurs when bacteria evolve mechanisms to survive exposure to "
    "antibiotics. Overuse and misuse of antibiotics are the primary drivers of this global "
    "health threat.",

    # Neurology
    "Alzheimer's disease is the most common cause of dementia, characterized by the "
    "accumulation of amyloid-beta plaques and tau neurofibrillary tangles in the brain.",

    "Dopamine is a neurotransmitter critical for motor control and reward pathways. "
    "Parkinson's disease results from the progressive loss of dopamine-producing neurons "
    "in the substantia nigra.",

    "The blood-brain barrier (BBB) is a selective semipermeable membrane that separates "
    "circulating blood from the brain's extracellular fluid, protecting neural tissue "
    "from toxins and pathogens.",

    # Genetics & Molecular Biology
    "CRISPR-Cas9 is a gene-editing technology derived from a bacterial immune defense "
    "mechanism. It uses guide RNA to direct the Cas9 enzyme to cut specific DNA sequences, "
    "enabling precise gene edits.",

    "Epigenetics refers to changes in gene expression that do not involve alterations to "
    "the DNA sequence. Mechanisms include DNA methylation and histone modification.",
]

SAMPLE_QUESTIONS = [
    "What is the role of metformin in treating diabetes?",
    "How does immunotherapy work in cancer treatment?",
    "What genes are associated with breast cancer?",
    "What causes Alzheimer's disease?",
    "How do statins lower cholesterol?",
    "What is the relationship between hypertension and heart disease?",
    "How does SARS-CoV-2 infect human cells?",
    "What is CRISPR-Cas9 used for?",
    "How does Parkinson's disease affect dopamine?",
    "What is insulin resistance?",
]

# Known biomedical entities in the dataset, used by GraphRAGPipeline to
# build the knowledge graph. Maps term → category.
ENTITY_TYPES = {
    # diseases
    "type 2 diabetes": "disease",
    "diabetes mellitus": "disease",
    "insulin resistance": "disease",
    "breast cancer": "disease",
    "ovarian cancer": "disease",
    "atherosclerosis": "disease",
    "hypertension": "disease",
    "heart failure": "disease",
    "covid-19": "disease",
    "alzheimer's disease": "disease",
    "parkinson's disease": "disease",
    "antibiotic resistance": "disease",
    # drugs / treatments
    "metformin": "drug",
    "atorvastatin": "drug",
    "pembrolizumab": "drug",
    "chemotherapy": "treatment",
    "immunotherapy": "treatment",
    "ace inhibitors": "treatment",
    "statins": "drug",
    "mrna vaccines": "treatment",
    # genes / proteins
    "brca1": "gene",
    "brca2": "gene",
    "tp53": "gene",
    "p53": "protein",
    "insulin": "protein",
    "dopamine": "neurotransmitter",
    # biology
    "insulin sensitivity": "process",
    "apoptosis": "process",
    "dna methylation": "process",
    "histone modification": "process",
    "crispr-cas9": "technology",
    "sars-cov-2": "pathogen",
    "hmg-coa reductase": "enzyme",
    "blood-brain barrier": "structure",
    "ldl cholesterol": "biomarker",
    "hba1c": "biomarker",
    "angiotensin ii": "protein",
    "ace2 receptor": "protein",
    "spike protein": "protein",
    "amyloid-beta": "protein",
    "tau": "protein",
    "pd-1": "protein",
    "t-cell": "cell",
    "substantia nigra": "structure",
    "epigenetics": "process",
    "mrna": "molecule",
}
