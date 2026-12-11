"""
NanoparticleExtractor
=====================
Hybrid extraction pipeline for nanoparticle study parameters.

Extraction strategy per feature type:
  - ~42 features  → regex / KeywordSearching / ParametersParser / MolarRatioFinder  (0 LLM calls)
  -  1 feature    → paragraph_classifier  (select relevant paper sections first)
"""

import re
import collections
from typing import Any, Dict, List, Optional, Tuple

from dataclasses import is_dataclass, asdict
import json

from pydantic import BaseModel, PrivateAttr

from xlmexlab.nanoparticle_data import NanoparticleData

from collections import OrderedDict

from pathlib import Path
import pandas as pd

from functools import lru_cache



# 1. CANONICAL DATABASE

CARGO_DB = OrderedDict({
    "alcohol_antagonist": [
        "Disulfiram",
    ],
    "alkaloid": [
        "Vinblastine",
        "Vincristine",
        "Vinorelbine",
    ],
    "alkylating_agent": [
        "Busulfan",
        "Carmustine",
        "Cyclophosphamide",
        "Melphalan",
        "Temozolomide",
        "Mitomycin C",
    ],
    "anthracenedione": [
        "Mitoxantrone",
    ],
    "anthracycline": [
        "Doxorubicin",
        "Daunorubicin",
        "Doxorubicin (liposomal formulation)",
        "Epirubicin",
        "Idarubicin",
    ],
    "anti_malarial": [
        "Chloroquine",
        "Hydroxychloroquine",
    ],
    "anti_tumourigenic_cytokine": [
        "Interferon gamma",
        "Interleukin-2",
    ],
    "anti_tumourigenic_cytokine_nucleic_acid": [
        "Interleukin-12 mRNA",
        "Interleukin-23 mRNA",
    ],
    "antibody": [
        "Anti-Programmed Death-Ligand 1 antibody",
        "Atezolizumab",
        "Avelumab",
        "Durvalumab",
        "Trastuzumab",
        "Ipilimumab",
        "Pembrolizumab",
        "Nivolumab",
    ],
    "antibody_drug_conjugate": [
        "Sacituzumab Govitecan",
        "Mertansine (emtansine)",
    ],
    "antifungal": [
        "Amphotericin B",
    ],
    "antigen": [
        "Neoantigen-encoding mRNA",
        "Ovalbumin",
        "Tumour cell lysate",
    ],
    "antigen_nucleic_acid": [
        "HER2 antigen-encoding mRNA",
    ],
    "antihelmintic_ribosome_inactivating": [
        "Mebendazole",
    ],
    "antimetabolite": [
        "Fluorouracil",
        "Cytarabine",
        "Gemcitabine",
        "Methotrexate",
        "Pemetrexed",
        "Capecitabine",
    ],
    "antitumor_antibiotic": [
        "Bleomycin",
    ],
    "antiviral_nucleic_acid": [
        "Acyclovir",
    ],
    "beta_blocker": [
        "Propranolol",
    ],
    "biologic": [
        "Filgrastim",
        "Granulocyte Colony-Stimulating Factor",
        "Lenograstim",
        "Pegfilgrastim",
    ],
    "biphosphonates": [
        "Alendronate",
        "Mannosylated Liposome Zoledronic Acid",
        "Mannosylated Nanoparticle Zoledronic Acid",
        "Zoledronic Acid",
    ],
    "boron_neutron_capture_therapy": [
        "Boronophenylalanine",
        "Sodium borocaptate",
    ],
    "cdk4_6_inhibitor_autophagy_inhibitor": [
        "Abemaciclib",
        "Palbociclib",
        "Ribociclib",
    ],
    "enzyme": [
        "Deoxyribonuclease",
        "Glucose oxidase",
        "L-asparaginase",
    ],
    "enzyme_inhibitor": [
        "Olaparib",
        "Talazoparib",
    ],
    "estrogen_receptor_modulator": [
        "Fulvestrant",
        "Tamoxifen",
    ],
    "gnrh_agonist": [
        "Goserelin",
        "Leuprolide",
    ],
    "hypoxic_cytotoxin": [
        "Banoxantrone",
        "Tirapazamine",
    ],
    "immunoadjuvant": [
        "Cyclic GMP-AMP",
        "CpG Oligodeoxynucleotide",
        "Vadimezan (5,6-Dimethylxanthenone-4-acetic acid)",
        "Imiquimod",
        "Polyinosinic-polycytidylic acid",
        "Resiquimod",
        "STING agonist (generic)",
        "TLR9 agonist (generic)",
        "Vadimezan (DMXAA)",
    ],
    "kinase_inhibitor": [
        "Acalabrutinib",
        "Afatinib",
        "Alectinib",
        "Copanlisib",
        "Alpelisib",
        "Brigatinib",
        "Bicalutamide",
        "Zanubrutinib",
        "Ceritinib",
        "Duvelisib",
        "Crizotinib",
        "Erlotinib",
        "Imatinib",
        "Ibrutinib",
        "Lapatinib",
        "Sorafenib",
        "Osimertinib",
        "Rapamycin",
        "Sunitinib",
    ],
    "ligand": [
        "C-peptide paclitaxel solid lipid nanoparticle",
        "Internalizing RGD peptide",
        "MMP-responsive peptide",
        "Arg-Gly-Asp peptide",
    ],
    "metal_compound": [
        "Gadolinium Diethylenetriamine Pentaacetic Acid",
    ],
    "natural_product": [
        "Berberine",
        "Lupeol",
        "Curcumin",
        "Epigallocatechin Gallate",
        "Ginsenoside",
        "Quercetin",
        "Resveratrol",
        "Betulin",
    ],
    "nitroxide_radical": [
        "4-Amino-TEMPO",
        "(2,2,6,6-Tetramethylpiperidin-1-yl)oxyl",
    ],
    "non_steroidal_anti_inflammatory": [
        "Acetylsalicylic acid",
        "Celecoxib",
        "Indomethacin",
    ],
    "nucleic_acid": [
        "AKT-targeting siRNA",
        "Anti-EGFR siRNA",
        "Base editor targeting BRCA1",
        "BCL-2-targeting siRNA",
        "Cas12a nuclease mRNA",
        "Cas9 + ESR1-targeting sgRNA",
        "Cas9 + HER2-targeting sgRNA",
        "Cas9 + PIK3CA-targeting sgRNA",
        "Cas9 nuclease mRNA",
        "Circular RNA",
        "CRISPR RNA",
        "EGFR-targeting siRNA",
        "EZH2-targeting siRNA",
        "Generic siRNA",
        "Glycoprotein 100 mRNA",
        "HER2 self-amplifying RNA",
        "Let-7 microRNA",
        "MicroRNA-10b",
        "MicroRNA-145",
        "MicroRNA-155",
        "MicroRNA-182-3p",
        "MicroRNA-200",
        "MicroRNA-21",
        "MicroRNA-34a",
        "MicroRNA-373",
        "MicroRNA",
        "MMP-9-targeting siRNA",
        "Personalized neoantigen mRNA (Moderna)",
        "Immune checkpoint mRNA (Moderna)",
        "Mucin-1 mRNA",
        "Mucin-1 self-amplifying RNA",
        "NY-ESO-1 self-amplifying RNA",
        "OX40 Ligand mRNA",
        "Tumour protein p53 mRNA",
        "PI3K-targeting siRNA",
        "Self-Amplifying RNA",
        "Single Guide RNA",
        "Short Hairpin RNA",
        "Small Interfering RNA",
        "TGF-β trap-encoding mRNA",
        "Tyrosinase-related protein 2 mRNA",
        "Wilms Tumour 1 antigen mRNA",
    ],
    "peripheral_vasostimulant": [
        "Nitroglycerin",
        "Sildenafil",
    ],
    "photosensitizer": [
        "Benzoporphyrin Derivative",
        "Chlorin e6",
        "Indocyanine Green",
        "Phthalocyanine",
        "Porphyrin",
        "Benzoporphyrin Derivative (BPD)",
    ],
    "photosensitizer_enzyme": [
        "Peroxidase",
    ],
    "platinum_prodrug": [
        "Carboplatin",
        "Cisplatin",
        "Nedaplatin",
        "Oxaliplatin",
    ],
    "proteasome_inhibitor": [
        "Bortezomib",
        "Carfilzomib",
    ],
    "proteinogenic_amino_acid": [
        "L-arginine",
        "L-glutamine",
    ],
    "purine_analog": [
        "Cladribine",
        "Clofarabine",
        "Fludarabine",
    ],
    "radioactive_element": [
        "Iodine-131",
        "Lutetium-177",
        "Copper-64",
        "Zirconium-89",
        "Yttrium-90",
    ],
    "reducing_and_complexing_thiol": [
        "Dithiothreitol",
        "Glutathione",
        "N-acetylcysteine",
    ],
    "ribonuclease": [
        "Onconase",
        "Ranpirnase",
    ],
    "rna_synthesis_inhibitor": [
        "Actinomycin D",
        "Eribulin",
        "Alpha-amanitin",
    ],
    "taxane": [
        "Paclitaxel (albumin-bound)",
        "Cabazitaxel",
        "Paclitaxel",
        "Docetaxel",
    ],
    "topoisomerase_inhibitor": [
        "Camptothecin",
        "Etoposide",
        "Irinotecan",
        "Topotecan",
        "SN-38",
    ],
    "tumour_necrosis_factor": [
        "Recombinant human TRAIL",
        "Dulanermin (recombinant human TRAIL)",
        "Tumour Necrosis Factor alpha",
    ],
})

# ---- added from the vocabulary review (661 papers, December 2026) ----
for _category, _names in {
    "natural_product": [
        "Gambogic acid",
        "Gambogic acid prodrug",
        "Neogambogic acid",
        "Gambogenic acid",
        "Celastrol",
        "Cryptotanshinone",
        "Rhein",
        "Emodin",
        "Shikonin",
        "Ginsenoside Rg3",
        "Ginsenoside Rh2",
        "Honokiol",
        "Silibinin",
        "Silymarin",
        "Ursolic acid",
        "Oleanolic acid",
        "Norcantharidin",
        "Piperlongumine",
        "Bufalin",
        "Borrelidin",
        "Crocetin",
        "Genipin",
        "Monensin",
        "Melittin",
        "Combretastatin A4",
        "Beta-lapachone",
        "Sulforaphane",
        "Thymoquinone",
        "Alpha-tocopheryl succinate",
        "17-hydroxy-jolkinolide B",
        "CDDO-Me",
    ],
    "alkaloid": [
        "Colchicine",
        "Brucine",
    ],
    "anti_malarial": [
        "Artemisinin",
        "Artesunate",
        "Artesunate dimer",
        "Artemether",
        "Dihydroartemisinin",
    ],
    "oxygen_carrier": [
        "Hemoglobin",
    ],
    "statin": [
        "Simvastatin",
        "Atorvastatin",
    ],
    "antidiabetic": [
        "Metformin",
    ],
    "antihypertensive": [
        "Losartan",
        "Hydralazine",
    ],
    "kinase_inhibitor": [
        "Gefitinib",
        "Lenvatinib",
        "Nintedanib",
        "Ponatinib",
        "Semaxanib",
        "Eganelisib (IPI-549)",
    ],
    "enzyme_inhibitor": [
        "Niraparib",
        "Panobinostat",
        "Ricolinostat",
        "DAPT (gamma-secretase inhibitor)",
        "BPTES",
        "NLG919",
        "Indoximod",
        "Epalrestat",
        "Galloflavin",
        "Etomoxir",
        "Letrozole",
        "Tariquidar",
    ],
    "checkpoint_inhibitor_small_molecule": [
        "BMS-202",
    ],
    "bromodomain_inhibitor": [
        "JQ1",
    ],
    "protein_degrader": [
        "dBET1",
        "dBET6",
        "DT2216",
    ],
    "ferroptosis_inducer": [
        "RSL3",
        "Erastin",
    ],
    "reducing_and_complexing_thiol": [
        "Buthionine sulfoximine",
        "Lipoic acid",
    ],
    "retinoid": [
        "Fenretinide",
        "Retinoic acid",
    ],
    "glucocorticoid": [
        "Dexamethasone",
    ],
    "arsenic_compound": [
        "Arsenic trioxide",
    ],
    "antiestrogen_other": [
        "Mifepristone",
    ],
    "non_steroidal_anti_inflammatory": [
        "Etoricoxib",
    ],
    "biphosphonates": [
        "Clodronate",
    ],
    "antihelmintic_ribosome_inactivating": [
        "Ivermectin",
        "Niclosamide",
    ],
    "antitumor_antibiotic": [
        "Echinomycin",
        "Toyocamycin",
    ],
    "iron_chelator": [
        "Deferasirox",
    ],
    "hypoxic_cytotoxin": [
        "Evofosfamide (TH-302)",
    ],
    "antimetabolite": [
        "2-Deoxyglucose",
    ],
    "alkyl_phospholipid": [
        "Edelfosine",
    ],
    "integrin_inhibitor": [
        "Cilengitide",
    ],
    "ligand": [
        "Plerixafor (AMD3100)",
    ],
    "immunoadjuvant": [
        "Monophosphoryl lipid A",
        "MSA-2",
        "diABZI",
        "Cyclic di-GMP",
        "Alpha-galactosylceramide (KRN7000)",
    ],
    "photosensitizer": [
        "IR-780",
        "IR-820",
        "IR-783",
        "IR-808",
        "Protoporphyrin IX",
        "Zinc phthalocyanine",
        "Aluminium phthalocyanine",
        "HPPH",
        "Hemoporfin (HMME)",
        "Pheophorbide a",
        "Temoporfin",
        "5-Aminolevulinic acid",
        "Cypate",
    ],
    "enzyme": [
        "Catalase",
        "Hyaluronidase",
        "Lactate oxidase",
    ],
    "antibody": [
        "Anti-Programmed Death-1 antibody",
        "Anti-CD47 antibody",
        "Anti-CTLA-4 antibody",
    ],
    "anti_tumourigenic_cytokine_nucleic_acid": [
        "Interleukin-15 mRNA",
        "Interleukin-15 plasmid",
        "Interferon gamma mRNA",
    ],
    "nucleic_acid": [
        "Messenger RNA (unspecified)",
        "Reporter mRNA",
        "Plasmid DNA",
        "CRISPR plasmid",
        "Lcn2 CRISPR knockout plasmid",
        "PD-L1-targeting siRNA",
        "CD47-targeting siRNA",
        "GPX4-targeting siRNA",
        "PLK1-targeting siRNA",
        "YTHDF3-targeting siRNA",
        "S100A4-targeting siRNA",
        "DANCR-targeting siRNA",
        "FMR1-targeting siRNA",
        "PKN3-targeting shRNA",
        "DNAzyme",
        "MicroRNA-451",
        "MicroRNA-1296",
        "MicroRNA-182",
        "MicroRNA-122",
        "PTPN14 mRNA",
        "STAT3-targeting siRNA",
        "Survivin-targeting siRNA",
        "Twist1-targeting siRNA",
        "VEGF-targeting siRNA",
        "hTERT circular RNA",
    ],
    "radioactive_element": [
        "Actinium-225",
        "Indium-111",
        "Technetium-99m",
    ],
    "antigen": [
        "Ovalbumin peptide",
    ],
}.items():
    _members = CARGO_DB.setdefault(_category, [])
    _members.extend(n for n in _names if n not in _members)

cargo_list = sorted({
    x for vals in CARGO_DB.values() for x in vals
})


# 2. HELPERS
SEP = r"[-_\s/]+"          # flexible separator
RNA = r"(?:rna)?"
WORD = r"\b"

def rx(term):
    return WORD + term + WORD


# 3. LITERATURE-SCALE NOMENCLATURE MAP
cargo_map = OrderedDict({
    rx(r"her2[-_\s/]+antigen[-_\s/]+mrna"): "HER2 antigen-encoding mRNA",
    rx(r"betulin"): "Betulin",
    rx(r"BN"): "Betulin",
    rx(r"antabuse"): "Disulfiram",
    rx(r"dsf"): "Disulfiram",
    rx(r"vinblastine"): "Vinblastine",
    rx(r"vincristine"): "Vincristine",
    rx(r"navelbine"): "Vinorelbine",
    rx(r"vinorelbine"): "Vinorelbine",
    rx(r"vinorelbine"): "Vinorelbine",
    rx(r"bcnu"): "Carmustine",
    rx(r"busulfan"): "Busulfan",
    rx(r"carmustine"): "Carmustine",
    rx(r"cyclophosphamide"): "Cyclophosphamide",
    rx(r"cyx"): "Cyclophosphamide",
    rx(r"cpa"): "Cyclophosphamide",
    rx(r"cytoxan"): "Cyclophosphamide",
    rx(r"melphalan"): "Melphalan",
    rx(r"temozolomide"): "Temozolomide",
    rx(r"tmz"): "Temozolomide",
    rx(r"temodar"): "Temozolomide",
    rx(r"doxorubicin"): "Doxorubicin",
    rx(r"adriamycin"): "Doxorubicin",
    rx(r"daunorubicin"): "Daunorubicin",
    rx(r"dox"): "Doxorubicin",
    rx(r"doxil"): "Doxorubicin (liposomal formulation)",
    rx(r"epirubicin"): "Epirubicin",
    rx(r"ellence"): "Epirubicin",
    rx(r"hydroxydaunorubicin"): "Doxorubicin",
    rx(r"caelyx"): "Doxorubicin",
    rx(r"myocet"): "Doxorubicin",
    rx(r"idarubicin"): "Idarubicin",
    rx(r"Idamycin"): "Idarubicin",
    rx(r"chloroquine"): "Chloroquine",
    rx(r"hydroxychloroquine"): "Hydroxychloroquine",
    rx(r"ifn[- ]?γ"): "Interferon gamma",
    rx(r"il[- ]?2"): "Interleukin-2",
    rx(r"il[- ]?12[-_\s/]+mrna"): "Interleukin-12 mRNA",
    rx(r"il[- ]?23[-_\s/]+mrna"): "Interleukin-23 mRNA",
    rx(r"anti[- ]?pd[- ]?l1"): "Anti-Programmed Death-Ligand 1 antibody",
    rx(r"atezolizumab"): "Atezolizumab",
    rx(r"avelumab"): "Avelumab",
    rx(r"bavencio"): "Avelumab",
    rx(r"durvalumab"): "Durvalumab",
    rx(r"herceptin"): "Trastuzumab",
    rx(r"imfinzi"): "Durvalumab",
    rx(r"ipilimumab"): "Ipilimumab",
    rx(r"keytruda"): "Pembrolizumab",
    rx(r"nivolumab"): "Nivolumab",
    rx(r"opdivo"): "Nivolumab",
    rx(r"pembrolizumab"): "Pembrolizumab",
    rx(r"tecentriq"): "Atezolizumab",
    rx(r"yervoy"): "Ipilimumab",
    rx(r"sacituzumab[-_\s/]+govitecan"): "Sacituzumab Govitecan",
    rx(r"trodelvy"): "Sacituzumab Govitecan",
    rx(r"amphotericin[-_\s/]+b"): "Amphotericin B",
    rx(r"neoantigen[-_\s/]+mrna"): "Neoantigen-encoding mRNA",
    rx(r"ova"): "Ovalbumin",
    rx(r"ova[-_\s/]+peptide"): "Ovalbumin peptide",
    rx(r"tumor[-_\s/]+lysate"): "Tumour cell lysate",
    rx(r"mebendazole"): "Mebendazole",
    rx(r"5[- ]?fluorouracil"): "Fluorouracil",
    rx(r"5[- ]?fu"): "Fluorouracil",
    rx(r"cytarabine"): "Cytarabine",
    rx(r"Ara-C"): "Cytarabine",
    rx(r"gemcitabine"): "Gemcitabine",
    rx(r"gem"): "Gemcitabine",
    rx(r"dFdC"): "Gemcitabine",
    rx(r"gemzar"): "Gemcitabine",
    rx(r"mtx"): "Methotrexate",
    rx(r"pemetrexed"): "Pemetrexed",
    rx(r"acyclovir"): "Acyclovir",
    rx(r"propranolol"): "Propranolol",
    rx(r"dm1"): "Mertansine (emtansine)",
    rx(r"filgrastim"): "Filgrastim",
    rx(r"g[- ]?csf"): "Granulocyte Colony-Stimulating Factor",
    rx(r"granocyte"): "Lenograstim",
    rx(r"lenograstim"): "Lenograstim",
    rx(r"neulasta"): "Pegfilgrastim",
    rx(r"neupogen"): "Filgrastim",
    rx(r"pegfilgrastim"): "Pegfilgrastim",
    rx(r"fosamax"): "Alendronate",
    rx(r"man[- ]?lp@zol"): "Mannosylated Liposome Zoledronic Acid",
    rx(r"man[- ]?np@zol"): "Mannosylated Nanoparticle Zoledronic Acid",
    rx(r"mannosylated[-_\s/]+liposome[-_\s/]+zol"): "Mannosylated Liposome Zoledronic Acid",
    rx(r"zol"): "Zoledronic Acid",
    rx(r"zoledronate"): "Zoledronic Acid",
    rx(r"zometa"): "Zoledronic Acid",
    rx(r"bpa"): "Boronophenylalanine",
    rx(r"bsh"): "Sodium borocaptate",
    rx(r"abemaciclib"): "Abemaciclib",
    rx(r"ibrance"): "Palbociclib",
    rx(r"kisqali"): "Ribociclib",
    rx(r"palbociclib"): "Palbociclib",
    rx(r"ribociclib"): "Ribociclib",
    rx(r"verzenio"): "Abemaciclib",
    rx(r"dnase"): "Deoxyribonuclease",
    rx(r"glucose[-_\s/]+oxidase"): "Glucose oxidase",
    rx(r"l[- ]?asparaginase"): "L-asparaginase",
    rx(r"lynparza"): "Olaparib",
    rx(r"talzenna"): "Talazoparib",
    rx(r"fulvestrant"): "Fulvestrant",
    rx(r"tamoxifen"): "Tamoxifen",
    rx(r"goserelin"): "Goserelin",
    rx(r"leuprolide"): "Leuprolide",
    rx(r"lupron"): "Leuprolide",
    rx(r"zoladex"): "Goserelin",
    rx(r"aq4n"): "Banoxantrone",
    rx(r"tirapazamine"): "Tirapazamine",
    rx(r"cgamp"): "Cyclic GMP-AMP",
    rx(r"cpg[-_\s/]+odn"): "CpG Oligodeoxynucleotide",
    rx(r"dmxaa"): "Vadimezan (5,6-Dimethylxanthenone-4-acetic acid)",
    rx(r"imiquimod"): "Imiquimod",
    rx(r"poly[-_\s/]+i:c"): "Polyinosinic-polycytidylic acid",
    rx(r"r837"): "Imiquimod",
    rx(r"r848"): "Resiquimod",
    rx(r"resiquimod"): "Resiquimod",
    rx(r"sting[-_\s/]+agonist"): "STING agonist (generic)",
    rx(r"tlr9[-_\s/]+agonist"): "TLR9 agonist (generic)",
    rx(r"vadimezan"): "Vadimezan (DMXAA)",
    rx(r"acalabrutinib"): "Acalabrutinib",
    rx(r"afatinib"): "Afatinib",
    rx(r"alecensa"): "Alectinib",
    rx(r"alectinib"): "Alectinib",
    rx(r"aliqopa"): "Copanlisib",
    rx(r"alpelisib"): "Alpelisib",
    rx(r"alunbrig"): "Brigatinib",
    rx(r"bicalutamide"): "Bicalutamide",
    rx(r"brigatinib"): "Brigatinib",
    rx(r"brukinsa"): "Zanubrutinib",
    rx(r"calquence"): "Acalabrutinib",
    rx(r"casodex"): "Bicalutamide",
    rx(r"ceritinib"): "Ceritinib",
    rx(r"copanlisib"): "Copanlisib",
    rx(r"copiktra"): "Duvelisib",
    rx(r"crizotinib"): "Crizotinib",
    rx(r"duvelisib"): "Duvelisib",
    rx(r"erlotinib"): "Erlotinib",
    rx(r"gilotrif"): "Afatinib",
    rx(r"gleevec"): "Imatinib",
    rx(r"ibrutinib"): "Ibrutinib",
    rx(r"imatinib"): "Imatinib",
    rx(r"imbruvica"): "Ibrutinib",
    rx(r"lapatinib"): "Lapatinib",
    rx(r"nexavar"): "Sorafenib",
    rx(r"osimertinib"): "Osimertinib",
    rx(r"piqray"): "Alpelisib",
    rx(r"RAP"): "Rapamycin",
    rx(r"sirolimus"): "Rapamycin",
    rx(r"sorafenib"): "Sorafenib",
    rx(r"sunitinib"): "Sunitinib",
    rx(r"sutent"): "Sunitinib",
    rx(r"tagrisso"): "Osimertinib",
    rx(r"tarceva"): "Erlotinib",
    rx(r"tykerb"): "Lapatinib",
    rx(r"xalkori"): "Crizotinib",
    rx(r"zanubrutinib"): "Zanubrutinib",
    rx(r"zykadia"): "Ceritinib",
    rx(r"c[- ]?peptide[- ]?sln[- ]?ptx"): "C-peptide paclitaxel solid lipid nanoparticle",
    rx(r"irgd"): "Internalizing RGD peptide",
    rx(r"mmp[- ]?responsive[-_\s/]+peptide"): "MMP-responsive peptide",
    rx(r"rgd[-_\s/]+peptide"): "Arg-Gly-Asp peptide",
    rx(r"gd[- ]?dtpa"): "Gadolinium Diethylenetriamine Pentaacetic Acid",
    rx(r"ber"): "Berberine",
    rx(r"berberine"): "Berberine",
    rx(r"curcumin"): "Curcumin",
    rx(r"diferuloylmethane"): "Curcumin",
    rx(r"egcg"): "Epigallocatechin Gallate",
    rx(r"epigallocatechin[-_\s/]+gallate"): "Epigallocatechin Gallate",
    rx(r"ginsenoside"): "Ginsenoside",
    rx(r"quercetin"): "Quercetin",
    rx(r"resveratrol"): "Resveratrol",
    rx(r"4[- ]?amino[- ]?tempo"): "4-Amino-TEMPO",
    rx(r"tempo"): "(2,2,6,6-Tetramethylpiperidin-1-yl)oxyl",
    rx(r"aspirin"): "Acetylsalicylic acid",
    rx(r"celecoxib"): "Celecoxib",
    rx(r"indomethacin"): "Indomethacin",
    rx(r"akt[-_\s/]+sirna"): "AKT-targeting siRNA",
    rx(r"anti[- ]?egfr[-_\s/]+sirna"): "Anti-EGFR siRNA",
    rx(r"base[-_\s/]+editor[-_\s/]+brca1"): "Base editor targeting BRCA1",
    rx(r"bcl[- ]?2[-_\s/]+sirna"): "BCL-2-targeting siRNA",
    rx(r"cas12a[-_\s/]+mrna"): "Cas12a nuclease mRNA",
    rx(r"cas9[-_\s/]+\+[-_\s/]+esr1[-_\s/]+sgrna"): "Cas9 + ESR1-targeting sgRNA",
    rx(r"cas9[-_\s/]+\+[-_\s/]+her2[-_\s/]+sgrna"): "Cas9 + HER2-targeting sgRNA",
    rx(r"cas9[-_\s/]+\+[-_\s/]+pik3ca[-_\s/]+sgrna"): "Cas9 + PIK3CA-targeting sgRNA",
    rx(r"cas9[-_\s/]+mrna"): "Cas9 nuclease mRNA",
    rx(r"circrna"): "Circular RNA",
    rx(r"crrna"): "CRISPR RNA",
    rx(r"egfr[-_\s/]+sirna"): "EGFR-targeting siRNA",
    rx(r"ezh2[-_\s/]+sirna"): "EZH2-targeting siRNA",
    rx(r"generic[-_\s/]+sirna"): "Generic siRNA",
    rx(r"gp100[-_\s/]+mrna"): "Glycoprotein 100 mRNA",
    rx(r"her2[-_\s/]+sarna"): "HER2 self-amplifying RNA",
    rx(r"htert[-_\s/]+circrna"): "hTERT circular RNA",
    rx(r"let[- ]?7"): "Let-7 microRNA",
    rx(r"mir[- ]?10b"): "MicroRNA-10b",
    rx(r"mir[- ]?145"): "MicroRNA-145",
    rx(r"mir[- ]?155"): "MicroRNA-155",
    rx(r"mir[- ]?182[- ]?3p"): "MicroRNA-182-3p",
    rx(r"mir[- ]?200"): "MicroRNA-200",
    rx(r"mir[- ]?21"): "MicroRNA-21",
    rx(r"mir[- ]?34a"): "MicroRNA-34a",
    rx(r"mir[- ]?373"): "MicroRNA-373",
    rx(r"mirna"): "MicroRNA",
    rx(r"mmp[- ]?9[-_\s/]+sirna"): "MMP-9-targeting siRNA",
    rx(r"mrna[- ]?4157"): "Personalized neoantigen mRNA (Moderna)",
    rx(r"mrna[- ]?4359"): "Immune checkpoint mRNA (Moderna)",
    rx(r"muc1[-_\s/]+mrna"): "Mucin-1 mRNA",
    rx(r"muc1[-_\s/]+sarna"): "Mucin-1 self-amplifying RNA",
    rx(r"ny[- ]?eso[- ]?1[-_\s/]+sarna"): "NY-ESO-1 self-amplifying RNA",
    rx(r"ox40l[-_\s/]+mrna"): "OX40 Ligand mRNA",
    rx(r"p53[-_\s/]+mrna"): "Tumour protein p53 mRNA",
    rx(r"pi3k[-_\s/]+sirna"): "PI3K-targeting siRNA",
    rx(r"sarna"): "Self-Amplifying RNA",
    rx(r"sgrna"): "Single Guide RNA",
    rx(r"shrna"): "Short Hairpin RNA",
    rx(r"sirna"): "Small Interfering RNA",
    rx(r"stat3[-_\s/]+sirna"): "STAT3-targeting siRNA",
    rx(r"survivin[-_\s/]+sirna"): "Survivin-targeting siRNA",
    rx(r"tgf[- ]?[βb][-_\s/]+trap[-_\s/]+mrna"): "TGF-β trap-encoding mRNA",
    rx(r"trp2[-_\s/]+mrna"): "Tyrosinase-related protein 2 mRNA",
    rx(r"twist1[-_\s/]+sirna"): "Twist1-targeting siRNA",
    rx(r"vegf[-_\s/]+sirna"): "VEGF-targeting siRNA",
    rx(r"wt1[-_\s/]+antigen[-_\s/]+mrna"): "Wilms Tumour 1 antigen mRNA",
    rx(r"nitroglycerin"): "Nitroglycerin",
    rx(r"sildenafil"): "Sildenafil",
    rx(r"bpd"): "Benzoporphyrin Derivative",
    rx(r"ce6"): "Chlorin e6",
    rx(r"icg"): "Indocyanine Green",
    rx(r"phthalocyanine"): "Phthalocyanine",
    rx(r"porphyrin"): "Porphyrin",
    rx(r"verteporfin"): "Benzoporphyrin Derivative (BPD)",
    rx(r"peroxidase"): "Peroxidase",
    rx(r"carboplatin"): "Carboplatin",
    rx(r"cbdca"): "Carboplatin",
    rx(r"cisplatin"): "Cisplatin",
    rx(r"cddp"): "Cisplatin",
    rx(r"ddp"): "Cisplatin",
    rx(r"nedaplatin"): "Nedaplatin",
    rx(r"oxaliplatin"): "Oxaliplatin",
    rx(r"l-ohp"): "Oxaliplatin",
    rx(r"oxa"): "Oxaliplatin",
    rx(r"eloxatin"): "Oxaliplatin",
    rx(r"bortezomib"): "Bortezomib",
    rx(r"carfilzomib"): "Carfilzomib",
    rx(r"kyprolis"): "Carfilzomib",
    rx(r"velcade"): "Bortezomib",
    rx(r"l[- ]?arginine"): "L-arginine",
    rx(r"l[- ]?glutamine"): "L-glutamine",
    rx(r"cladribine"): "Cladribine",
    rx(r"clofarabine"): "Clofarabine",
    rx(r"fludarabine"): "Fludarabine",
    rx(r"131i"): "Iodine-131",
    rx(r"177lu"): "Lutetium-177",
    rx(r"64cu"): "Copper-64",
    rx(r"89zr"): "Zirconium-89",
    rx(r"90y"): "Yttrium-90",
    rx(r"DTT"): "Dithiothreitol",
    rx(r"glutathione"): "Glutathione",
    rx(r"gsh"): "Glutathione",
    rx(r"n[- ]?acetyl[- ]?(?:l[- ]?)?cysteine"): "N-acetylcysteine",
    rx(r"nac"): "N-acetylcysteine",
    rx(r"onconase"): "Onconase",
    rx(r"ranpirnase"): "Ranpirnase",
    rx(r"actinomycin[-_\s/]+d"): "Actinomycin D",
    rx(r"eribulin"): "Eribulin",
    rx(r"halaven"): "Eribulin",
    rx(r"α[- ]?amanitin"): "Alpha-amanitin",
    rx(r"abraxane"): "Paclitaxel (albumin-bound)",
    rx(r"cabazitaxel"): "Cabazitaxel",
    rx(r"nab[- ]?paclitaxel"): "Paclitaxel (albumin-bound)",
    rx(r"ptx"): "Paclitaxel",
    rx(r"taxol"): "Paclitaxel",
    rx(r"paclitaxel"): "Paclitaxel",
    rx(r"taxotere"): "Docetaxel",
    rx(r"docetaxel"): "Docetaxel",
    rx(r"dtx"): "Docetaxel",
    rx(r"dtxl"): "Docetaxel",
    rx(r"camptothecin"): "Camptothecin",
    rx(r"etoposide"): "Etoposide",
    rx(r"vp-16"): "Etoposide",
    rx(r"vp16"): "Etoposide",
    rx(r"campto(?:sar)?"): "Irinotecan",
    rx(r"irinotecan"): "Irinotecan",
    rx(r"topotecan"): "Topotecan",
    rx(r"hycamtin"): "Topotecan",
    rx(r"dulanermin"): "Recombinant human TRAIL",
    rx(r"tnf[- ]?α"): "Tumour Necrosis Factor alpha",
    rx(r"trail"): "Dulanermin (recombinant human TRAIL)",
    rx(r"htrail"): "Dulanermin (recombinant human TRAIL)",
    rx(r"lupeol"): "Lupeol",
    rx(r"fagarasterol"): "Lupeol",
    rx(r"fagarsterol"): "Lupeol",
    rx(r"monogynol[-_\s/]+b"): "Lupeol",
    rx(r"clerodol"): "Lupeol",
    rx(r"farganasterol"): "Lupeol",
    rx(r"lupenol"): "Lupeol",
    rx(r"tsl[- ]?lup"): "Lupeol",
    rx(r"capecitabine"): "Capecitabine",
    rx(r"xeloda"): "Capecitabine",
    rx(r"mitoxantrone"): "Mitoxantrone",
    rx(r"mitozantrone"): "Mitoxantrone",
    rx(r"novantrone"): "Mitoxantrone",
    rx(r"mitomycin[-_\s/]*c"): "Mitomycin C",
    rx(r"bleomycin"): "Bleomycin",
    rx(r"blm"): "Bleomycin",
    rx(r"sn[- ]?38"): "SN-38",
    rx(r"cpt[- ]?11"): "Irinotecan",
    rx(r"cpt(?![- ]?\d)"): "Camptothecin",   # substitui o rx(r"cpt"): não apanha CPT-11

})

# 3b. ADDED FROM THE VOCABULARY REVIEW (661 papers, December 2026)
# Specific names go FIRST, because parser_nanoparticles.extract_cargos stops at the first hit.
_reviewed = OrderedDict({
    rx(r"gambogic acid"): "Gambogic acid",
    rx(r"neogambogic acid"): "Neogambogic acid",
    rx(r"gambogenic acid"): "Gambogenic acid",
    rx(r"celastrol"): "Celastrol",
    rx(r"cryptotanshinone"): "Cryptotanshinone",
    rx(r"rhein"): "Rhein",
    rx(r"emodin"): "Emodin",
    rx(r"shikonin"): "Shikonin",
    rx(r"ginsenoside[- ]?rg3"): "Ginsenoside Rg3",
    rx(r"ginsenoside[- ]?rh2"): "Ginsenoside Rh2",
    rx(r"honokiol"): "Honokiol",
    rx(r"silibinin"): "Silibinin",
    rx(r"silybin"): "Silibinin",
    rx(r"silymarin"): "Silymarin",
    rx(r"ursolic acid"): "Ursolic acid",
    rx(r"oleanolic acid"): "Oleanolic acid",
    rx(r"norcantharidin"): "Norcantharidin",
    rx(r"piplartine"): "Piperlongumine",
    rx(r"piperlongumine"): "Piperlongumine",
    rx(r"bufalin"): "Bufalin",
    rx(r"borrelidin"): "Borrelidin",
    rx(r"crocetin"): "Crocetin",
    rx(r"crocetinate"): "Crocetin",
    rx(r"genipin"): "Genipin",
    rx(r"monensin"): "Monensin",
    rx(r"melittin"): "Melittin",
    rx(r"combretastatin[- ]?a[- ]?4"): "Combretastatin A4",
    rx(r"(?:β|beta)[- ]?lapachone"): "Beta-lapachone",
    rx(r"sulforaphane"): "Sulforaphane",
    rx(r"thymoquinone"): "Thymoquinone",
    rx(r"17-hydroxy-jolkinolide b"): "17-hydroxy-jolkinolide B",
    rx(r"cddo[- ]?me"): "CDDO-Me",
    rx(r"colchicine"): "Colchicine",
    rx(r"brucine"): "Brucine",
    rx(r"artemisinin"): "Artemisinin",
    rx(r"artesunate"): "Artesunate",
    rx(r"artemether"): "Artemether",
    rx(r"dihydroartemisinin"): "Dihydroartemisinin",
    rx(r"ha?emoglobin"): "Hemoglobin",
    rx(r"simvastatin"): "Simvastatin",
    rx(r"atorvastatin"): "Atorvastatin",
    rx(r"metformin"): "Metformin",
    rx(r"losartan"): "Losartan",
    rx(r"hydralazine"): "Hydralazine",
    rx(r"gefitinib"): "Gefitinib",
    rx(r"lenvatinib"): "Lenvatinib",
    rx(r"nintedanib"): "Nintedanib",
    rx(r"ponatinib"): "Ponatinib",
    rx(r"su5416"): "Semaxanib",
    rx(r"semaxanib"): "Semaxanib",
    rx(r"ipi[- ]?549"): "Eganelisib (IPI-549)",
    rx(r"niraparib"): "Niraparib",
    rx(r"panobinostat"): "Panobinostat",
    rx(r"ricolinostat"): "Ricolinostat",
    rx(r"acy[- ]?1215"): "Ricolinostat",
    rx(r"bptes"): "BPTES",
    rx(r"nlg[- ]?919"): "NLG919",
    rx(r"indoximod"): "Indoximod",
    rx(r"nlg[- ]?8189"): "Indoximod",
    rx(r"epalrestat"): "Epalrestat",
    rx(r"galloflavin"): "Galloflavin",
    rx(r"etomoxir"): "Etomoxir",
    rx(r"letrozole"): "Letrozole",
    rx(r"tariquidar"): "Tariquidar",
    rx(r"bms[- ]?202"): "BMS-202",
    rx(r"jq1"): "JQ1",
    rx(r"dbet1"): "dBET1",
    rx(r"dbet6"): "dBET6",
    rx(r"dt2216"): "DT2216",
    rx(r"rsl3"): "RSL3",
    rx(r"erastin"): "Erastin",
    rx(r"buthionine[- ]sulfoximine"): "Buthionine sulfoximine",
    rx(r"lipoic acid"): "Lipoic acid",
    rx(r"fenretinide"): "Fenretinide",
    rx(r"retinoic acid"): "Retinoic acid",
    rx(r"dexamethasone"): "Dexamethasone",
    rx(r"arsenic trioxide"): "Arsenic trioxide",
    rx(r"mifepristone"): "Mifepristone",
    rx(r"ru[- ]?486"): "Mifepristone",
    rx(r"etoricoxib"): "Etoricoxib",
    rx(r"clodronate"): "Clodronate",
    rx(r"ivermectin"): "Ivermectin",
    rx(r"niclosamide"): "Niclosamide",
    rx(r"echinomycin"): "Echinomycin",
    rx(r"toyocamycin"): "Toyocamycin",
    rx(r"deferasirox"): "Deferasirox",
    rx(r"th[- ]?302"): "Evofosfamide (TH-302)",
    rx(r"evofosfamide"): "Evofosfamide (TH-302)",
    rx(r"2[- ]?deoxy[- ]?(?:d[- ]?)?glucose"): "2-Deoxyglucose",
    rx(r"edelfosine"): "Edelfosine",
    rx(r"cilengitide"): "Cilengitide",
    rx(r"amd[- ]?3100"): "Plerixafor (AMD3100)",
    rx(r"plerixafor"): "Plerixafor (AMD3100)",
    rx(r"mpla"): "Monophosphoryl lipid A",
    rx(r"monophosphoryl lipid a"): "Monophosphoryl lipid A",
    rx(r"msa[- ]?2"): "MSA-2",
    rx(r"diabzi"): "diABZI",
    rx(r"cdgmp"): "Cyclic di-GMP",
    rx(r"c-di-gmp"): "Cyclic di-GMP",
    rx(r"cyclic di[- ]?gmp"): "Cyclic di-GMP",
    rx(r"krn[- ]?7000"): "Alpha-galactosylceramide (KRN7000)",
    rx(r"ir[- ]?780"): "IR-780",
    rx(r"ir[- ]?820"): "IR-820",
    rx(r"ir[- ]?783"): "IR-783",
    rx(r"ir[- ]?808"): "IR-808",
    rx(r"ppix"): "Protoporphyrin IX",
    rx(r"protoporphyrin[- ]?ix"): "Protoporphyrin IX",
    rx(r"znpc"): "Zinc phthalocyanine",
    rx(r"alpcs?4?"): "Aluminium phthalocyanine",
    rx(r"alclpc"): "Aluminium phthalocyanine",
    rx(r"hpph"): "HPPH",
    rx(r"hemoporfin"): "Hemoporfin (HMME)",
    rx(r"hmme"): "Hemoporfin (HMME)",
    rx(r"pheophorbide[- ]?a"): "Pheophorbide a",
    rx(r"temoporfin"): "Temoporfin",
    rx(r"5[- ]?ala"): "5-Aminolevulinic acid",
    rx(r"5[- ]?aminolevulinic acid"): "5-Aminolevulinic acid",
    rx(r"cypate"): "Cypate",
    rx(r"catalase"): "Catalase",
    rx(r"hyaluronidase"): "Hyaluronidase",
    rx(r"lactate oxidase"): "Lactate oxidase",
    rx(r"(?:anti[- ]?|α|a)pd[- ]?1"): "Anti-Programmed Death-1 antibody",
    rx(r"(?:anti[- ]?|α|a)cd47"): "Anti-CD47 antibody",
    rx(r"(?:anti[- ]?|α|a)ctla[- ]?4"): "Anti-CTLA-4 antibody",
    rx(r"il[- ]?15[- ]mrna"): "Interleukin-15 mRNA",
    rx(r"pil[- ]?15"): "Interleukin-15 plasmid",
    rx(r"pdna"): "Plasmid DNA",
    rx(r"plasmid dna"): "Plasmid DNA",
    rx(r"crispr plasmids?"): "CRISPR plasmid",
    rx(r"si[- ]?pd[- ]?l1"): "PD-L1-targeting siRNA",
    rx(r"si[- ]?cd47"): "CD47-targeting siRNA",
    rx(r"si[- ]?gpx4"): "GPX4-targeting siRNA",
    rx(r"si[- ]?plk1"): "PLK1-targeting siRNA",
    rx(r"si[- ]?ythdf3"): "YTHDF3-targeting siRNA",
    rx(r"si[- ]?s100a4"): "S100A4-targeting siRNA",
    rx(r"si[- ]?dancr"): "DANCR-targeting siRNA",
    rx(r"si[- ]?fmr1"): "FMR1-targeting siRNA",
    rx(r"sh[- ]?pkn3"): "PKN3-targeting shRNA",
    rx(r"dnazyme"): "DNAzyme",
    rx(r"mir[- ]?451"): "MicroRNA-451",
    rx(r"mir[- ]?1296"): "MicroRNA-1296",
    rx(r"mir[- ]?122"): "MicroRNA-122",
    rx(r"225ac"): "Actinium-225",
    rx(r"111in"): "Indium-111",
    rx(r"99mtc"): "Technetium-99m",
    rx(r"vcr"): "Vincristine",
    rx(r"hcq"): "Hydroxychloroquine",
    rx(r"dxr"): "Doxorubicin",
    rx(r"doxoves"): "Doxorubicin (liposomal formulation)",
    rx(r"mmc"): "Mitomycin C",
    rx(r"mitomycin"): "Mitomycin C",
    rx(r"tpz"): "Tirapazamine",
    rx(r"onivyde"): "Irinotecan",
    rx(r"gox"): "Glucose oxidase",
    rx(r"emtansine"): "Mertansine (emtansine)",
    rx(r"7-ethyl-10-hydroxy[- ]?camptothecin"): "SN-38",
    rx(r"(?:α|a)pd[- ]?l1"): "Anti-Programmed Death-Ligand 1 antibody",
    rx(r"sirnas"): "Small Interfering RNA",
    rx(r"mirnas"): "MicroRNA",
    rx(r"micrornas"): "MicroRNA",
    rx(r"grna"): "Single Guide RNA",
    rx(r"circular rna"): "Circular RNA",
    rx(r"cpg odns"): "CpG Oligodeoxynucleotide",
    rx(r"si[- ]?vegf"): "VEGF-targeting siRNA",
    rx(r"amiloride"): "Amiloride",
})

# Every CARGO_DB name is also recognised when it is written out in full. Left out: names that are
# only a label ("X (generic)") and the lab reagents / cytokines that are nearly always NOT the cargo.
ASSAY_CARGOS = {"Peroxidase", "Deoxyribonuclease", "L-glutamine", "Dithiothreitol", "Glutathione",
                "Tumour Necrosis Factor alpha", "Interferon gamma", "Interleukin-2",
                # added after the test on 662 papers: assay enzymes, uptake inhibitors, macrophage depletion
                "Hyaluronidase", "Catalase", "Colchicine", "Monensin", "Clodronate", "Hemoglobin"}
_full = OrderedDict()
for _n in sorted(cargo_list, key=len, reverse=True):
    if "(" not in _n and _n not in ASSAY_CARGOS and _n not in cargo_map.values():
        _full[rx(re.escape(_n))] = _n
    elif "(" not in _n and _n not in ASSAY_CARGOS:
        _full.setdefault(rx(re.escape(_n)), _n)
cargo_map = OrderedDict(list(_reviewed.items()) + list(_full.items()) +
                        [(k, v) for k, v in cargo_map.items() if k not in _reviewed])

# 4. COMPILE
COMPILED_MAP = [
    (re.compile(pattern, re.I), canonical)
    for pattern, canonical in cargo_map.items()
]

#Risky aliases (comparison only on upper case)
STRICT_ALIASES = {
    # (alias_regex, canonical)
    "ds": "Disulfiram", "bn": "Betulin", "rap": "Rapamycin", "ber": "Berberine",
    "nac": "N-acetylcysteine", "gem": "Gemcitabine", "cpt": "Camptothecin",
    "ova": "Ovalbumin", "mtx": "Methotrexate", "dox": "Doxorubicin",
    "ptx": "Paclitaxel", "tmz": "Temozolomide", "zol": "Zoledronic Acid",
    "dtt": "Dithiothreitol", "gsh": "Glutathione", "ce6": "Chlorin e6",
    "icg": "Indocyanine Green", "bpd": "Benzoporphyrin Derivative",
}
CASE_SENSITIVE_ALIASES = {"gem", "rap", "ova", "ber", "bn", "nac", "trail", "mmc", "vcr"}

# Short abbreviations found by hand in twelve papers. The full names were already in
# CARGO_DB, but these papers only ever write the abbreviation, so nothing matched.
# They are matched with the exact capitalisation the papers use: "Hol" in lower case
# would hit "alcohol" fragments and "AMI" in lower case would hit "amine".
EXACT_CASE_ALIASES = [
    (re.compile(r"(?<![A-Za-z0-9])Ola(?![A-Za-z0-9])"), "Olaparib"),
    (re.compile(r"(?<![A-Za-z0-9])Hol(?![A-Za-z0-9])"), "Honokiol"),
    (re.compile(r"(?<![A-Za-z0-9])HNK(?![A-Za-z0-9])"), "Honokiol"),
    (re.compile(r"(?<![A-Za-z0-9])CbTX(?![A-Za-z0-9])"), "Cabazitaxel"),
    (re.compile(r"(?<![A-Za-z0-9])AMI(?![A-Za-z0-9])"), "Amiloride"),
]

# An ASSAY_CARGOS name counts as a cargo only when the text says it is loaded or encapsulated:
# "horseradish peroxidase", "DNase I", "RPMI with L-glutamine" and "TNF-α levels" do not.
_LOADED_BEFORE = re.compile(r"(?:loaded with|encapsulat\w*|co-?deliver\w* (?:of )?|deliver\w* of|"
                            r"containing)\s+(?:[\w-]+\s+){0,2}$", re.I)
_LOADED_AFTER = re.compile(r"^\s*[-@]?\s*(?:loaded|encapsulated|co-?loaded)", re.I)


def _is_loaded(text: str, start: int, end: int) -> bool:
    return bool(_LOADED_BEFORE.search(text[max(0, start - 80):start]) or _LOADED_AFTER.match(text[end:end + 25]))




# type
ORGANIC_NP_KEYWORDS = [
    "lipid-polymer","liposome", "lipid nanoparticle", "solid lipid nanoparticle", "liposomal",
    "polymeric nanoparticle", "micelle", "dendrimer", "niosome",
    "exosome", "polymersome", "nanoemulsion", "lipoplex", "polyplex",
    "nanostructured lipid carrier", "cationic liposome", "ionizable LNP", "small unilamellar vesicles", "multilamellar",
]

ORGANIC_NP_ABBR = ["NP", "LNP", "LNPs", "PLGA", "PLA", "SLN", "NLC", "SUV", "MLV", "MLVs", "LUV", "NLC"]

INORGANIC_NP_KEYWORDS = [
    "gold nanoparticle", "iron oxide", "silica", "quantum dot", "silver nanoparticle",
    "zinc oxide", "titanium dioxide", "carbon nanotube", "graphene",
    "mesoporous silica", "calcium phosphate", "copper sulfide",
    "manganese dioxide", "prussian blue",
]

INORGANIC_NP_ABBR = ["AuNP", "SPION", "MSN", "GdNP", "Fe3O4", "TiO2", "ZnO", "AgNP", "SiO2", "CNT", "QD", "SPION", "MSN"]
 
# subtype
SUBTYPE_MAP = {
    "liposome": {
        "keywords": ["liposome", "liposomal", "liposomes","unilamellar", "multilamellar"],
        "abbr": [ "MLV", "LUV"] #"SUV"
    },

    "LNP": {
        "keywords": ["lipid nanoparticle", "ionizable lipid nanoparticle"],
        "abbr": ["LNP", "LNPs"]
    },

    "SLN": {
        "keywords": ["solid lipid nanoparticle"],
        "abbr": ["SLN"]
    },

    "NLC": {
        "keywords": ["nanostructured lipid carrier"],
        "abbr": ["NLC"]
    },

    "lipid-polymer hybrid": {
        "keywords": ["lipid-polymer hybrid nanoparticle", "lipid polymer hybrid nanoparticle",
                     "lipid-polymer hybrid", "lipid polymer hybrid"],
        "abbr": ["LPHN", "LPHNs"]
    },

    "nanocrystal": {
        "keywords": ["drug nanocrystal", "nanocrystal", "nanosuspension"],
        "abbr": []
    },

    "microbubble": {
        "keywords": ["microbubble", "ultrasound contrast agent"],
        "abbr": ["MBs"]
    },

    "polymeric": {
        "keywords": [ "polymeric nanoparticle", "polymersome", "polyplex",],
        "abbr": ["PLGA","PLA"]
    },

    "micelle": {
        "keywords": ["micelle", "polymeric micelle"],
        "abbr": []
    },

    "dendrimer": {
        "keywords": ["dendrimer",],
        "abbr": ["PAMAM"]
    },

    "niosome": {
        "keywords": ["niosome"],
        "abbr": ["NISM"]
    },

    "lipoplex": {
        "keywords": ["lipoplex", "cationic lipid-DNA complex"],
        "abbr": []
    }
}
 
# ── charge
POSITIVE_KEYWORDS = [
    "positive zeta",
]
NEGATIVE_KEYWORDS = [
    "negative zeta",
]
NEUTRAL_KEYWORDS = [
    "neutral", "zwitterionic", "near-neutral", "PEGylated neutral",
]
 
# ── shape
SPHERE_KEYWORDS = ["spherical", "sphere", "spheroid"]
ROD_KEYWORDS    = ["rod", "rod-shaped", "elongated", "cylindrical"]
DISK_KEYWORDS   = ["disc", "disk", "discoidal", "flat nanoparticle"]
OTHERS_KEYWORDS  = ["star", "cube", "plate", "clusters"]
 
# ── lamellarity 
UNILAMELLAR_KEYWORDS   = [ "unilamellar", "small unilamellar", "large unilamellar",]
UNILAMELLAR_ABBR = ["SUV", "SUVs", "LUV"]

MULTILAMELLAR_KEYWORDS = ["multilamellar", "multi-lamellar"]
MULTILAMELLAR_ABBR = ["MLV", "MLVs"]
 
# ── lipid composition 
LIPID_KEYWORDS = [
    # structural phospholipids
    "MSPC", "monostearoyl phosphatidylcholine", "SPC", "DPPC", "DSPC", "DOPC", "DOPE", "HSPC", "hydrogenated soy phosphatidylcholine", "DPPE", "DMPC", "POPC", "POPE",
    "phosphatidylcholine", "sphingomyelin", "span 60", "SM", "lyso-PC", "lyso-PE",

    "Span 20", "Span 40", "Span 80",     # bare "span" also matched "life span"

    # sterols
    "cholesterol hemisuccinate", "CHEMS", "cholesterol", "chol", "CHO", "CHOL", "choles-terol", "beta-sitosterol", "ergosterol",

    # PEG-lipids
    "DSPE-PEG", "DSPE-PEG2000", "DSPE-MPEG2000", "DSPE- PEG2000", "DSPE-PEG_2000", "DSPE- PEG_2000", "DSPE- MPEG2000", "DSPE- MPEG" , "DSPE- PEG",
    "C14-PEG2000","C14- PEG2000", "PEG-DMG", "PEG- DMG", "PEG2000-Cer16", "PEG-DSPE", "PEG-DMPE", "PED-DPPE", "mPEG2000-DSPE", "mPEG2000 DSPE",

    # ionizable lipids
    "DLin-MC3-DMA", "MC3", "SM-102", "ALC-0315",
    "lipid A9", "C12-200", "OF-02", "5A2-SC8", "CKK-E12", "DLin-KC2-DMA",
    "DODAP", "DOTAP", "DOTMA", "GenVoy-ILM", "Lipid H", "DLODAP", "DODMA", "DSDMA", "L-319",
    
    #Imaging lipid
    "Gd.DOTA.DSA", # Gd.DOTA.DSA for MRI imagining
    "CF750.DSA", # for lipid fluorescence imagining 

    # added from the vocabulary review (661 papers, December 2026)
    "DMG-PEG2000", "DMG-PEG", "ALC-0159", "DPPG", "DOPG", "DSPG", "DMPG", "POPG", "DOPS", "DPPS", "DSPS",
    "EPC", "EPG", "SOPC", "MPPC", "DPPA", "DDAB", "DC-cholesterol", "DC-Chol", "DSPE-PEOz", "lecithin",
    "egg yolk lecithin", "egg lecithin", "soy lecithin", "soybean lecithin", "soybean phospholipids",
    "soybean phospholipid", "soy phosphatidylcholine", "soybean phosphatidylcholine",
    "egg phosphatidylcholine", "hydrogenated soybean phosphatidylcholine", "phosphatidylserine",
    "Compritol", "Precirol", "mPEG_2000-DSPE", "mPEG_2000 DSPE", "PEG2000-DSPE", "PEG2000-DMG",
    "Sunbright GM-020", "Sunbright DMG-PEG2000", "SUNBRIGHT GM-020",
    "LPC",
]
# longest first: otherwise "SM-102" is read as "SM" and "DC-cholesterol" as "cholesterol"
LIPID_KEYWORDS = sorted(dict.fromkeys(LIPID_KEYWORDS), key=len, reverse=True)


NORMALIZATION_MAP = {
    "monostearoyl phosphatidylcholine": "MSPC",
    "SPC": "SPC",                        # soy phosphatidylcholine, NOT MSPC
    "choles-terol":"cholesterol",
    "CHO": "cholesterol",
    "chol": "cholesterol",
    "CHOL": "cholesterol",
    "DSPE- PEG2000": "DSPE-PEG2000",
    "DSPE- MPEG2000": "DSPE-MPEG2000",
    "DSPE- PEG_2000": "DSPE-PEG2000",
    "DSPE-PEG_2000": "DSPE-PEG2000",
    "mPEG2000-DSPE": "DSPE-PEG2000",  # escolher forma dominante
    "mPEG2000 DSPE": "DSPE-PEG2000",
    "mPEG_2000-DSPE": "DSPE-PEG2000",  # escolher forma dominante
    "mPEG_2000 DSPE": "DSPE-PEG2000",
    "hydrogenated soy phosphatidylcholine": "HSPC",
    "hydrogenated soybean phosphatidylcholine": "HSPC",
    "cholesterol hemisuccinate": "CHEMS",
    "LPC": "lyso-PC",
    "Sunbright GM-020": "DMG-PEG2000",
    "SUNBRIGHT GM-020": "DMG-PEG2000",
    "Sunbright DMG-PEG2000": "DMG-PEG2000",
    "sphingomyelin": "SM",
    "phosphatidylserine": "PS",
    "MC3": "DLin-MC3-DMA",

}

# added from the vocabulary review (661 papers, December 2026). The keys are compared without case,
# spaces or punctuation (parser_nanoparticles._alnum_key), so one spelling covers its variants.
NORMALIZATION_MAP.update({
    "ALC0159": "ALC-0159",
    "ALC0315": "ALC-0315",
    "Arachidonic acid": "arachidonic acid",
    "β-sitosterol": "beta-sitosterol",
    "C6-Ceramide": "C6-ceramide",
    "Caprylic/capric triglyceride": "caprylic/capric triglyceride",
    "triglycerides of caprylic/capric acid": "caprylic/capric triglyceride",
    "C16-PEG2000 Ceramide": "ceramide C16-PEG2000",
    "PEG_2000-Cer_16": "ceramide C16-PEG2000",
    "Cetyl palmitate": "cetyl palmitate",
    "Cholesteryl hemisuccinate": "CHEMS",
    "Cholesteryl hemisuccinate (CHEMS": "CHEMS",
    "cholesterol (CH": "cholesterol",
    "Cholesterol (Chol": "cholesterol",
    "chol-PEG": "cholesterol-PEG",
    "mPEG-CHOL": "cholesterol-PEG",
    "cholesterol-PEG-amine": "cholesterol-PEG-NH2",
    "Chol-PEG2000": "cholesterol-PEG2000",
    "chol-PEG2K": "cholesterol-PEG2000",
    "chol-PEG5K": "cholesterol-PEG5000",
    "compritol": "Compritol",
    "compritol 888": "Compritol",
    "DC Cholesterol": "DC-cholesterol",
    "DC-Chol": "DC-cholesterol",
    "DLinDMA": "DLin-DMA",
    "Dlin-MC3": "DLin-MC3-DMA",
    "Dlin-MC3-DMA": "DLin-MC3-DMA",
    "DLin-MC3-MDA": "DLin-MC3-DMA",
    "mPEG-DMG": "DMG-PEG",
    "PEG-DMG": "DMG-PEG",
    "DMG-PEG2k": "DMG-PEG2000",
    "DMG-PEG_2000": "DMG-PEG2000",
    "PEG2000-DMG": "DMG-PEG2000",
    "DMGPEG_2000-biotin": "DMG-PEG2000-biotin",
    "FA-DMG-PEG2000": "DMG-PEG2000-folate",
    "1,2-dimyristoyl-sn-glycero-3-phosphocholine": "DMPC",
    "1,2-dioleoyl-sn-glycero-3-phosphocholine": "DOPC",
    "1,2-dioleoyl-sn-glycero-3-phosphocholine (DOPC": "DOPC",
    "1,2-dioleoyl-sn-glycerol-3-phosphocholine": "DOPC",
    "dioleoylphosphatidylcholine": "DOPC",
    "1,2-Dioleoyl-sn-glycero-3-phosphoethanolamine": "DOPE",
    "1,2-Dioleoyl-sn-glycero-3-phosphoethanolamine (DOPE": "DOPE",
    "2-dioleoyl-sn-glycerol-3-phosphoethanolamine (DOPE": "DOPE",
    "Dioleoyl phosphoethanolamine": "DOPE",
    "Dioleoylphosphatidylethanolamine": "DOPE",
    "PEG-DOPE": "DOPE-PEG",
    "MAL-PEG-DOPE": "DOPE-PEG-maleimide",
    "RGD-DOPE-PEG": "DOPE-PEG-RGD",
    "DOPE-PEG_2000": "DOPE-PEG2000",
    "1,2-dioleoyl-3-trimethylammonium-propane": "DOTAP",
    "2-dioleoyl trimethylammonium propane (DOTAP": "DOTAP",
    "cationic DOTAP": "DOTAP",
    "cationic DOTAP liposomes": "DOTAP",
    "Dotap": "DOTAP",
    "1,2-dipalmitoyl-sn-glycero-3-phosphocholine": "DPPC",
    "1,2-Dipalmitoyl-sn-glycero-3-phosphocholine (DPPC": "DPPC",
    "dipalmitoyl phosphatidylcholine": "DPPC",
    "Dipalmitoyl phosphatidylcholine (DPPC": "DPPC",
    "DPPE-PEG-NH_2": "DPPE-PEG-NH2",
    "RGD-PEG-DPPE": "DPPE-PEG-RGD",
    "mPEG_2000 -DPPE": "DPPE-PEG2000",
    "DPPE - PEG_2000 - NH_2": "DPPE-PEG2000-NH2",
    "1,2-distearoyl-sn-glycero-3-phosphocholine": "DSPC",
    "1,2-Distearyl-sn-glycero-3-phosphocholine": "DSPC",
    "distearoyl phosphatidylcholine": "DSPC",
    "DSPC-mPEG2000": "DSPC-PEG2000",
    "1,2-distearoyl-sn-glycero-3-phosphoethanolamine": "DSPE",
    "2-distaaryl-sn-glycero-3-phosphoethanolamine": "DSPE",
    "DSPE- MPEG": "DSPE-PEG",
    "DSPE- mPEG": "DSPE-PEG",
    "DSPE- PEG": "DSPE-PEG",
    "DSPE- PEG": "DSPE-PEG",
    "DSPE-mPEG": "DSPE-PEG",
    "DSPE-PEG-Me": "DSPE-PEG",
    "mPEG-DSPE": "DSPE-PEG",
    "PEG-DSPE": "DSPE-PEG",
    "DSPE-PEG-Biotin": "DSPE-PEG-biotin",
    "COOH-PEG-DSPE": "DSPE-PEG-COOH",
    "DSPE-PEG-carboxy": "DSPE-PEG-COOH",
    "DSPE-mPEG-cRGD": "DSPE-PEG-cRGD",
    "DSPE-PEGcRGD": "DSPE-PEG-cRGD",
    "DSPE-PEG-FA": "DSPE-PEG-folate",
    "FA-DSPE-PEG": "DSPE-PEG-folate",
    "FA-PEG-DSPE": "DSPE-PEG-folate",
    "DSPE-PEG-Mal": "DSPE-PEG-maleimide",
    "Mal-PEG-DSPE": "DSPE-PEG-maleimide",
    "DSPE-PEG-Man": "DSPE-PEG-mannose",
    "DSPE-PEG-Mannose": "DSPE-PEG-mannose",
    "DSPE-PEG-NH_2": "DSPE-PEG-NH2",
    "RGD-PEG-DSPE": "DSPE-PEG-RGD",
    "mPEG_1000-DSPE": "DSPE-PEG1000",
    "Folate-PEG 1000 -DSPE": "DSPE-PEG1000-folate",
    "DSPE-PEG_1000-NH_2": "DSPE-PEG1000-NH2",
    "1,2-distearoyl-sn-glycero-3-phosphoethanolamine-N-[methoxy(polyethylene glycol)-2000": "DSPE-PEG2000",
    "1,2-distearoyl-sn-glycero-3-phosphoethanolamine-N-[methoxy(polyethylene glycol)-2000] (DSPE - mPEG_2000": "DSPE-PEG2000",
    "1,2-distearoyl-sn-glycero-3-phosphoethanolamine-N-methoxyPEG2000": "DSPE-PEG2000",
    "1,2-distearyl-sn-glycero-3-phosphoethanolamine-N-[methoxy(polyethylene glycol)-2000": "DSPE-PEG2000",
    "DSPE - mPEG_2k": "DSPE-PEG2000",
    "DSPE- MPEG2000": "DSPE-PEG2000",
    "DSPE-mPEG2 kDa": "DSPE-PEG2000",
    "DSPE-MPEG2000": "DSPE-PEG2000",
    "DSPE-mPEG2000": "DSPE-PEG2000",
    "DSPE-PEG(2 kDa": "DSPE-PEG2000",
    "DSPE-PEG-2000-methoxy": "DSPE-PEG2000",
    "DSPE-PEG2000-M": "DSPE-PEG2000",
    "DSPE-PEG2k": "DSPE-PEG2000",
    "DSPE-PEG_2000-OMe": "DSPE-PEG2000",
    "DSPE-PEG_2K-OMe": "DSPE-PEG2000",
    "mPEG-2k-DSPE": "DSPE-PEG2000",
    "mPEG-DSPE 2000": "DSPE-PEG2000",
    "PEG-DSPE2000": "DSPE-PEG2000",
    "PEG2000-DSPE": "DSPE-PEG2000",
    "DSPE-mPEG2000-biotin": "DSPE-PEG2000-biotin",
    "DSPE-PEG (2000)-biotin": "DSPE-PEG2000-biotin",
    "1,2-distearyl-sn-glycero-3-phosphoethanolamine-N-[carboxy(poly(ethylene glycol))-2000": "DSPE-PEG2000-COOH",
    "COOH-PEG2000-DSPE": "DSPE-PEG2000-COOH",
    "DSPE-PEG (2 kDa) carboxylic acid": "DSPE-PEG2000-COOH",
    "DSPE-PEG(2000)-COOH": "DSPE-PEG2000-COOH",
    "DSPE-PEG2K-COOH": "DSPE-PEG2000-COOH",
    "cRGD-DSPE-mPEG2000": "DSPE-PEG2000-cRGD",
    "cRGD-DSPE-PEG2000": "DSPE-PEG2000-cRGD",
    "DSPE-PEG2000-c(RGDfK": "DSPE-PEG2000-cRGD",
    "DSPE-PEG2K-cRGD": "DSPE-PEG2000-cRGD",
    "DSPE-PEG2K-DBCO": "DSPE-PEG2000-DBCO",
    "DSPE-PEG_2000-DBCO": "DSPE-PEG2000-DBCO",
    "DSPE-PEG2000-FA": "DSPE-PEG2000-folate",
    "DSPE-PEG2000-Fol": "DSPE-PEG2000-folate",
    "DSPE-PEG2000-Folate": "DSPE-PEG2000-folate",
    "DSPE-PEG2K-Fol": "DSPE-PEG2000-folate",
    "FA-DSPE-PEG2000": "DSPE-PEG2000-folate",
    "DSPE PEG_2000-iRGD peptide": "DSPE-PEG2000-iRGD",
    "DSPE-mPEG2000-iRGD": "DSPE-PEG2000-iRGD",
    "DSPE-PEG_2000-iRGD": "DSPE-PEG2000-iRGD",
    "iRGD-DSPE-mPEG2000": "DSPE-PEG2000-iRGD",
    "iRGD-DSPE-PEG-2000": "DSPE-PEG2000-iRGD",
    "1,2-distearoyl-sn-glycero-3-phosphoethanolamine-N-[maleimide(polyethylene glycol)-2000": "DSPE-PEG2000-maleimide",
    "DSPE - PEG_2k-maleimide": "DSPE-PEG2000-maleimide",
    "DSPE-mPEG2000-Maleimide": "DSPE-PEG2000-maleimide",
    "DSPE-PEG 2K Mal": "DSPE-PEG2000-maleimide",
    "DSPE-PEG_2000-Mal": "DSPE-PEG2000-maleimide",
    "DSPE-PEG_2000-maleimide": "DSPE-PEG2000-maleimide",
    "Mai-PEG_2000-DSPE": "DSPE-PEG2000-maleimide",
    "Mal-mPEG_2000-DSPE": "DSPE-PEG2000-maleimide",
    "MAL-PEG_2000-DSPE": "DSPE-PEG2000-maleimide",
    "DSPE-PEG2000-Man": "DSPE-PEG2000-mannose",
    "DSPE-PEG_2000-mannose": "DSPE-PEG2000-mannose",
    "1,2-distearoyl-sn-glycero-3-phosphoethanolamine-N-(amino(polyethylene glycol)-2000": "DSPE-PEG2000-NH2",
    "DSPE-mPEG2000-NH_2": "DSPE-PEG2000-NH2",
    "DSPE-PEG2000-amine": "DSPE-PEG2000-NH2",
    "DSPE-PEG2K-NH_2": "DSPE-PEG2000-NH2",
    "DSPE-PEG_2000-NH_2": "DSPE-PEG2000-NH2",
    "DSPE-PEG_2000-NHS": "DSPE-PEG2000-NHS",
    "NHS - PEG_2000 -DSPE": "DSPE-PEG2000-NHS",
    "DSPE-mPEG_3400": "DSPE-PEG3400",
    "DSPE-PEG(3400": "DSPE-PEG3400",
    "DSPE-PEG 3400^- Mal": "DSPE-PEG3400-maleimide",
    "DSPE-PEG_3400-maleimide": "DSPE-PEG3400-maleimide",
    "Mal-PEG3400-DSPE": "DSPE-PEG3400-maleimide",
    "DSPE-PEG_3400-NHS": "DSPE-PEG3400-NHS",
    "RGD-PEG3400-DSPE": "DSPE-PEG3400-RGD",
    "DSPE - mPEG_5k": "DSPE-PEG5000",
    "DSPE - PEG_5k": "DSPE-PEG5000",
    "DSPE-mPEG 5 k-CRGD": "DSPE-PEG5000-cRGD",
    "Egg lecithin": "egg lecithin",
    "egg yolk lecithin": "egg lecithin",
    "yolk lecithin": "egg lecithin",
    "E-SM": "egg sphingomyelin",
    "Egg sphingomyelin": "egg sphingomyelin",
    "Egg PC": "EPC",
    "egg phosphatidylcholine": "EPC",
    "EYPC": "EPC",
    "phosphatidylcholine (EPC": "EPC",
    "egg phosphatidylglycerol": "EPG",
    "Egg phosphatidylglycerol (EPG": "EPG",
    "Gd.DOTA. DSA": "Gd.DOTA.DSA",
    "Glycerin monostearate": "glyceryl monostearate",
    "glycerol monosterate": "glyceryl monostearate",
    "glyceryl monosterate": "glyceryl monostearate",
    "fully hydrogenated soy phosphatidylcholine": "HSPC",
    "Hydrogenated soybean phosphatidylcholine (HSPC": "HSPC",
    "Lecithin": "lecithin",
    "Lecithin (PC": "lecithin",
    "Egg yolk lecithin E80": "Lipoid E80",
    "egg yolk phospholipids E80": "Lipoid E80",
    "lipoid S100": "Lipoid S100",
    "S100 phospholipid": "Lipoid S100",
    "S100PC": "Lipoid S100",
    "Soy lecithin S100": "Lipoid S100",
    "LysoPhosphatidylCholine": "lyso-PC",
    "Lyso-PE": "lyso-PE",
    "migloyl": "Miglyol 812",
    "Mygliol 812": "Miglyol 812",
    "1-Palmitoyl-2-hydroxy sn-glycero-3-phosphocholine": "MPPC",
    "1-stearoyl-2-hydroxy-sn-glycero-3-phosphatidylcholine (MSPC": "MSPC",
    "1-stearoyl-2-hydroxy-sn-glycero-3-phosphocholine (MSPC": "MSPC",
    "Oleic acid": "oleic acid",
    "oleic acids": "oleic acid",
    "L- α -phosphatidylethanolamine": "PE",
    "phosphatidylethanolamine": "PE",
    "phosphatidylethanolamines": "PE",
    "phosphatidylglycerol": "PG",
    "phosphatidylglycerols": "PG",
    "L- α -phosphatidylcholine": "phosphatidylcholine",
    "Phosphatidylcholine": "phosphatidylcholine",
    "Phospholipid 90H": "Phospholipon 90H",
    "PL90H": "Phospholipon 90H",
    "precirol": "Precirol",
    "Precirol ATO 5": "Precirol",
    "sphingomyelins": "SM",
    "SM102": "SM-102",
    "NaOL": "sodium oleate",
    "1-stearoyl-2-oleoyl-sn-glycero-3-phosphocholine": "SOPC",
    "injectable soybean lecithin": "soy lecithin",
    "Soja bean lecithin": "soy lecithin",
    "Soja lecithin": "soy lecithin",
    "Soy lecithin": "soy lecithin",
    "soya lecithin": "soy lecithin",
    "Soyabean lecithin": "soy lecithin",
    "Soybean lecithin": "soy lecithin",
    "soybean lecithin (LC": "soy lecithin",
    "Soy phospholipids": "soybean phospholipids",
    "soybean phospholipid": "soybean phospholipids",
    "span 20": "Span 20",
    "Span® 40": "Span 40",
    "Sorbitane monostearate": "Span 60",
    "Span 60": "Span 60",
    "Sorbitan Monooleate": "Span 80",
    "Natural soybean phosphatidylcholine": "SPC",
    "Soja phosphatidylcholine": "SPC",
    "Soy phosphatidylcholine": "SPC",
    "Soy phosphatidylcholine (SPC": "SPC",
    "Soy-PC": "SPC",
    "Soyabean phosphatidylcholine": "SPC",
    "SoyaPC": "SPC",
    "Soybean phosphatidylcholine": "SPC",
    "Stearic acid": "stearic acid",
    "Stearic acid (SA": "stearic acid",
    "Octadecylamine": "stearylamine",
    "Stearylamine": "stearylamine",
    "D- α Tocopheryl polyethylene glycol 1000 succinate (TPGS": "TPGS",
    "d-alpha tocopheryl polyethylene glycol 1000 succinate": "TPGS",
    "Tween® 40": "Tween 40",
    "Polyoxyethylene sorbitan monooleate": "Tween 80",
    "polysorbate 80": "Tween 80",
    "tween 80": "Tween 80",
    "Vitamin E": "vitamin E",
})
# every lipid keyword without its own entry keeps its own spelling: dppc / Dppc -> DPPC
_seen = {k.lower() for k in NORMALIZATION_MAP}
for _k in LIPID_KEYWORDS:
    if _k.lower() not in _seen:
        NORMALIZATION_MAP[_k] = _k
        _seen.add(_k.lower())

PHOSPHATIDYLCHOLINES = {"SPC","DPPC", "DSPC", "DOPC", "DOPE", "HSPC", "DPPE", "DMPC", "POPC", "POPE"}

GENERIC_TERMS = {
      "phosphatidylcholine": PHOSPHATIDYLCHOLINES,
}
 
# stimulus responsive 
STIMULUS_MAP = {
    "pH-sensitive":          ["pH-sensitive", "pH-responsive", "acid-responsive", "pH-triggered", "endosomal pH", "tumor acidic pH"],
    "Thermosensitive":       ["thermosensitive", "temperature-responsive", "heat-sensitive", "thermo-responsive", "LTSL"],
    "Redox-sensitive":       ["redox-sensitive", "redox-responsive", "GSH-responsive", "glutathione", "disulfide bond", "ROS-responsive", "reactive oxygen species", "H2O2-responsive"],
    "Enzyme-responsive":     ["enzyme-responsive", "MMP-responsive", "protease-triggered", "cathepsin", "furin-cleavable", "MMP-2", "MMP-9", "hyaluronidase-responsive"],
    "Light-triggered":       ["light-triggered", "photo-responsive", "photosensitive", "NIR-responsive", "azobenzene"],
    "Hypoxia-responsive":    ["hypoxia-responsive", "hypoxia-triggered", "nitroimidazole", "azobenzene hypoxia"],
}

FUNC_GROUPS = r"(?:-(?:COOH|NH2|maleimide|mal|biotin|folate|FA|OMe|SH|N3|azide|NHS))?"

# A ratio run: not preceded by a letter or digit (so "C18:1" acyl chains and
# "mPEG2000: 1,2-distearoyl" are not ratios) and not followed by another digit.
_RATIO_RUN = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)?(?:\s*[:/]\s*\d+(?:\.\d+)?)+(?!\.?\d)")

# A number:number run near these words is not a lipid ratio: it is a solvent mixture,
# a mobile phase, a charge ratio or a buffer.
_RATIO_CONTEXT_BAD = re.compile(
    r"chloroform|methanol|acetonitrile|dichloromethane|ethyl acetate|hexane|"
    r"\bv\s*/\s*v\b|\bv/v\b|volume ratio|mobile phase|flow rate|gradient|"
    r"\bN\s*/\s*P\b|\bN:P\b|nitrogen[- ]to[- ]phosphate|charge ratio|"
    r"formic acid|trifluoroacetic|buffer|\bpH\b|dilut|centrifug|\brpm\b",
    re.IGNORECASE)

# These words say the run IS the lipid ratio.
_RATIO_CONTEXT_GOOD = re.compile(
    r"molar ratio|mole ratio|mol ratio|mass ratio|weight ratio|\bw\s*/\s*w\b|\bw/w\b|"
    r"\bmol\s*%|molar percentage|at a ratio of|in a ratio of|ratio of",
    re.IGNORECASE)
pattern = r"\b(" + "|".join(map(re.escape, LIPID_KEYWORDS)) + r")" + FUNC_GROUPS + r"\b"




# bioconjugation
COVALENT_KEYWORDS     = ["covalent", "crosslinked", "thioether", "amide bond", "maleimide", "click chemistry",
                          "NHS ester", "EDC coupling", "disulfide conjugation", "mannose-modified" ]
ELECTROSTATIC_KEYWORDS  = ["electrostatic",	"electrostatically bound", "electrostatically adsorbed", "ionic interaction", "ionic interactions", "ionic complex"
                           	"ionic complexation", "polyelectrolyte complex", "polyelectrolyte complexation", "ion pairing", "charge interaction", "charge-mediated", 
                            "charge-driven assembly", "self-assembly", "layer-by-layer assembly", "LbL assembly", "electrostatic self-assembly", "non-covalent interaction", 
                            "noncovalent interaction", "physical adsorption", "adsorbed", "surface adsorption", "physisorption"]
 
# PEG 
PEG_KEYWORDS     = ["PEGylated", "PEG-coated", "PEG-modified", "DSPE-PEG",
                     "DSPE-MPEG2000", "PEG2000", "stealth liposome", "DMG-PEG2000",
                     "C14-PEG2000", "long-circulating"  "DMG-PEG2000", "PEG-DMG","PEG2000-Cer16",]

NON_PEG_KEYWORDS = ["non-PEGylated", "without PEG", "PEG-free",
                     "PEG-alternative", "polysarcosine", "polyoxazoline", ]
 
# coating 
MONOLAYER_KEYWORDS  = ["monolayer", "single layer", "single coating"]
MULTILAYER_KEYWORDS = ["multilayer", "multi-layer", "layer-by-layer", "LbL",
                        "double coating", "lipid shell", "hybrid core-shell"]

SURFACE_MODIFIER_KEYWORDS = [
    "hyaluronic acid", "HA coating", "HA-coated", "HA-modified",
    "mannose-modified", "folate-modified", "transferrin-modified",
    "aptamer-functionalized", "antibody-conjugated", "decorated", "HA-"
]

# targeting 

PASSIVE_TARGETING_KEYWORDS = [
    "passive targeting", "passively targeted", "passively targets", "passively accumulate",
    "passive tumor targeting", "passive tumour targeting",
    "passive accumulation", "passive delivery",
    "enhanced permeability and retention", "enhanced permeability retention",
    "EPR effect", "EPR-mediated", "EPR-based",
]
PASSIVE_TARGETING_ABBR = ["EPR"]          # case-sensitive, whole token

ACTIVE_TARGETING_KEYWORDS = [
    "active targeting", "actively targeted", "actively targets", "actively target",
    "ligand-targeted", "receptor-targeted", "targeting ligand", "targeting moiety",
    "targeted liposome", "targeted nanoparticle", "targeted delivery",
]

# ligands that are only evidence when attached to the particle
TARGETING_LIGANDS = (
    r"folate|folic acid|transferrin|RGD|iRGD|aptamer|AS1411|hyaluronic acid|HA|"
    r"mannose|galactose|lactoferrin|biotin|peptide|antibody|anti-[A-Za-z0-9-]+|"
    r"affibody|nanobody|trastuzumab|cetuximab|EGF|CD44|CD47|FR|TfR|EGFR|HER2|integrin|αvβ3|"
    r"nucleolin|CD47|LRP|asialoglycoprotein|GLUT1"
)
ATTACHMENT = (
    r"modified|conjugated|functionalized|functionalised|decorated|coated|"
    r"grafted|labeled|labelled|targeted|-?linked"
)
ACTIVE_LIGAND_RX = re.compile(
    rf"\b(?:{TARGETING_LIGANDS})[-\s]+(?:{ATTACHMENT})\b"
    rf"|\b(?:{ATTACHMENT})\s+(?:with|by)\s+(?:{TARGETING_LIGANDS})\b",
    re.I,
)

ACTIVE_RECEPTOR_RX = re.compile(
    rf"\b(?:{TARGETING_LIGANDS})\s+receptors?[-\s]+(?:mediated|targeted|targeting|binding|dependent)\b"
    rf"|\breceptor[-\s]+mediated\s+(?:uptake|endocytosis|internali[sz]ation|targeting|delivery)\b"
    rf"|\b(?:{TARGETING_LIGANDS})[-\s]+(?:mediated|targeted|targeting)\s+(?:uptake|endocytosis|internali[sz]ation|delivery)\b"
    rf"|\bligand[-\s]+receptor\b",
    re.I,
)

EPR_NEGATIVE_RX = re.compile(
    r"(?:limit\w*|heterogene\w*|insufficient|poor|lack\w*|beyond|overcome|"
    r"not\s+rely|independent\s+of|without)\W+(?:\w+\W+){0,4}EPR"
    r"|EPR\W+(?:\w+\W+){0,4}(?:limit\w*|heterogene\w*|insufficient|controvers\w*)",
    re.I,
)



# drug loading 
DRUG_LOADING_MAP = {
    "Passive entrapment": {
        "keywords": ["passive entrapment", "passive loading", "thin film hydration", "solvent injection"],
        "abbr": []
    },

    "Active loading (pH gradient)": {
        "keywords": ["active loading", "pH gradient", "remote loading", "ammonium sulfate", "citrate buffer"],
        "abbr": []
    },

    "Bilayer intercalation": {
        "keywords": ["bilayer intercalation", "membrane intercalation", "lipophilic", "hydrophobic drug"],
        "abbr": []
    },

    "Surface conjugation": {
        "keywords": ["surface conjugation", "surface conj", "surface-conjugated", "surface-adsorbed"],
        "abbr": []
    },

    "Nucleic acid complexation": {
        "keywords": ["complexation", "electrostatic complexation", "electrostatic encapsulation", "siRNA loading", "mRNA encapsulation", "plasmid condensation", "siRNA targeting", "mRNA"
        ],
        "abbr": ["N/P"]
    },

    "Antibody-drug conjugate (ADC)": {
        "keywords": [ "antibody-drug conjugate", "drug-linker", "site-specific conjugation"],
        "abbr": ["ADC", "DAR"]
    },

    "Proliposome method": {
        "keywords": [ "proliposome", "pro-liposome"],
        "abbr": []
    },

    "Solvent injection / Nanoprecipitation": {
        "keywords": ["ethanol injection", "solvent injection", "nanoprecipitation", "solvent displacement", "microfluidic mixing", "rapid mixing"],
        "abbr": []
    },

    "Reverse-phase evaporation": {
        "keywords": ["reverse-phase evaporation", "REV method"],
        "abbr": ["REV"]
    },

    "Hydration-assisted encapsulation": {
        "keywords": ["freeze-thaw", "freeze thaw", "rehydration", "hydration"],
        "abbr": []
    },

    "Size reduction / Homogenization": {
        "keywords": ["high-pressure homogenization", "extrusion", "sonication", "microfluidizer"],
        "abbr": ["HPH"]
    },

    "Co-loading": {
        "keywords": ["co-loaded", "dual-loaded", "co-encapsulation", "simultaneous loading"],
        "abbr": []
    }
}
 
# dosing 
SINGLE_DOSE_KEYWORDS   = ["single dose", "single injection", "one injection",
                           "single administration", "single i.v."]



NUMBER_WORDS = r"(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)"

FREQ_PERIOD = r"(?:day|week|month|cycle|\d+\s*days?|\d+\s*weeks?)"

MULTIPLE_DOSE_PATTERNS = [
    rf"every\s+{NUMBER_WORDS}\s+(?:days?|weeks?|hours?)",
    rf"every\s+(?:other\s+)?(?:day|week|month)",
    rf"(?:each|per|a)\s+(?:day|week|month)",          # "each week", "per week", "a week"
    rf"(?:once|twice|{NUMBER_WORDS}\s+times)\s+(?:a|per|each)\s+(?:day|week|month)",
    rf"(?:once|twice)\s+(?:daily|weekly)",
    r"\b(?:daily|weekly|biweekly|bi-weekly)\b",
    r"\bq\.?d\.?\b", r"\bb\.?i\.?d\.?\b", r"\bq\d+d\b",
    r"\brepeated\b", r"\bmultiple\s+doses?\b",
    r"\bcycles?\b", r"\bon\s+days\b",
]
MULTIPLE_RX = [re.compile(p, re.I) for p in MULTIPLE_DOSE_PATTERNS]

# "single dose" immediately followed by a frequency is NOT a one-time dose
SINGLE_BUT_REPEATED_RX = re.compile(
    rf"single\s+(?:dose|injection|administration)s?\s+(?:each|per|every|a)\s+{FREQ_PERIOD}",
    re.I,
)

 
# route and subroutes
SYSTEMIC_ROUTES = {
    "intraperitoneal": {
        "words": ["intraperitoneal", "intraperitoneally", "intra-peritoneal"],
        "abbr":  ["i.p.", "i.p", "IP", "I.P.", "I.P"],
    },
    "oral": {
        "words": ["oral gavage", "oral administration", "orally administered",
                  "orally", "by gavage", "per os"],
        "abbr":  ["p.o.", "PO", "P.O", "P.O."],
    },
    "subcutaneous": {   # drug route only, not the tumor model
        "words": ["subcutaneous injection", "subcutaneously"],
        "abbr":  ["s.c.", "s.q.", "SC", "S.Q","S.C", "S.Q.", "S.C."],
    },
    "intravenous": {
        "words": ["intravenous", "intravenously", "intra-venous", "tail vein", "tail-vein"],
        "abbr":  ["i.v.", "i.v", "IV", "I.V", "I.V." ],
    },
}

LOCAL_ROUTES = {
    "intratumoral": {
        "words": [
            "intratumoral", "intratumorally", "intra-tumoral", "intra-tumorally",
            "intratumoural", "intratumourally", "intra-tumoural",
            "intratumural", "instratumural",          # misspellings
            "peritumoral", "peri-tumoral", "peritumoural",
        ],
        "abbr":  ["i.t.", "i.t", "IT", "I.T", "I.T."],
    },
    "intratracheal_instillation": {
        "words": ["intratracheal", "intratracheally", "intra-tracheal",
                  "tracheal instillation", "intranasal instillation"],
        "abbr":  [],
    },
    "inhalation": {
        "words": ["inhalation", "inhaled", "aerosol", "nebulized", "nebulised"],
        "abbr":  [],
    },
    "intradermal": {
        "words": ["intradermal", "intradermally", "intra-dermal"],
        "abbr":  ["i.d.", "ID", "I.D", "I.D."],
    },
    "intramammary": {
        "words": ["intramammary", "intra-mammary", "intraductal", "intra-ductal"],
        "abbr":  [],
    },
    "percutaneous": {
        "words": ["percutaneous", "percutaneously", "transdermal",
                  "dermal application"],
        "abbr":  [],
    },
}

REGIONAL_ROUTES = {   # neither cleanly local nor systemic; 
    "intra_arterial": {
        "words": ["intra-arterial", "intraarterial", "intra-arterially",
                  "hepatic artery infusion"],
        "abbr":  ["i.a.", "IA"],
    },
}

# route configuration 
ROUTE_GROUPS = OrderedDict([
    ("Systemic", SYSTEMIC_ROUTES),
    ("Local",    LOCAL_ROUTES),
    ("Regional", REGIONAL_ROUTES),
])
# reverse lookup: "intravenous" -> "Systemic", "intratumoral" -> "Local"...
SUBROUTE_TO_GROUP = {
    sub: group
    for group, routes in ROUTE_GROUPS.items()
    for sub in routes
}

#FP
# lowercase phrases that make an "IV"/"IT"
ROUTE_FALSE_POSITIVE_CONTEXT = ["stage iv", "grade iv", "iv breast cancer", "type iv", "% ID"]

# short, upper-case abbreviations (IV, IT, ID, IA, IP, PO, SC, SQ) collide with
# ordinary text, so we only accept them next to administration language
ROUTE_ADMIN_CONTEXT_RX = re.compile(
    r"inject|administ|dos(?:e|ed|ing)|mg\s*/\s*kg|[µμu]g|treat|via\b|route|infus",
    re.I,
)

# "subcutaneously injected 1×10^6 4T1 cells" is tumor inoculation, not the drug route
INOCULATION_RX = re.compile(
    r"\bcells?\b|\d\s*[×x]\s*10\s*\^?\s*\d|cells\s*/\s*(?:mouse|animal)", re.I
)
DRUG_CONTEXT_RX = re.compile(
    r"mg\s*/\s*kg|[µμu]g|nanoparticle|liposom|LNP|formulation|drug|dose|PBS control|concentration", re.I
)



# therapy types
THERAPY_MAP = {
    "Chemotherapy":              {"keywords": ["chemotherapy", "chemo", "chemoterapeutic", "anticancer drug",
                                  "doxorubicin", "paclitaxel", "docetaxel",
                                  "gemcitabine", "carboplatin", "cisplatin",
                                  "eribulin", "capecitabine", "nab-paclitaxel",
                                  "abraxane", "sacituzumab govitecan"],
                                  "abbr": ["ADC", "DOX", "PTX"]},

    "Gene therapy":              {"keywords": ["gene therapy", "gene silencing", "gene delivery",
                                  "antisense oligonucleotide"], 
                                  "abbr": ["ASO","CRISPR", "Cas9", "cas9"]},   

    "Immunotherapy":             {"keywords": ["immunotherapy", "immune checkpoint",
                                  "anti-PD1", "anti-PD-1", "anti-PD-L1",
                                  "checkpoint inhibitor", "atezolizumab",
                                  "pembrolizumab", "nivolumab", "ipilimumab",
                                  "tumor microenvironment reprogramming",
                                  "macrophage polarization", "M1 polarization",
                                  "innate immune activation", "STING agonist",
                                  "toll-like receptor", "TLR agonist"], 
                                  "abbr": ["CTLA-4", "TIM-3", "LAG-3", "PD-L1"]},

    "Photodynamic therapy":      {"keywords": ["photodynamic",  "photosensitizer",
                                  "ROS generation", "singlet oxygen", "chlorin e6"], 
                                  "abbr": ["PDT",]}, 

    "Photothermal therapy":      {"keywords": ["photothermal", "NIR irradiation",
                                  "laser irradiation"],
                                  "abbr": ["PTT"]},

    "Radiotherapy":              {"keywords": ["radiotherapy", "radiation therapy",
                                  "radiosensitization", "radiodynamic", "boron neutron capture"], 
                                  "abbr": []},

    "Ultrasound":                {"keywords": ["sonodynamic", "focused ultrasound", "ultrasound therapy",
                                    "ultrasound-triggered", "ultrasound-mediated"],
                                  "abbr": ["HIFU"]},

    "Magnetic Hyperthermia":     {"keywords": ["magnetic hyperthermia", "magnetically induced hyperthermia", "magnetic fluid hyperthermia",
                                "magnetic nanoparticle hyperthermia", "magnetic heating", "magnetically induced heating",
                                "magnetothermal therapy", "magnetothermal treatment", "magnetothermal"], 
                                  "abbr": ["MFH", "MNP hyperthermia"]},    

    "Radiofrequency":                {"keywords": ["radiofrequency", "radio frequency"], 
                                  "abbr": ["RF"]} 
}

# Cargo categories associated to a certain therapy

CHEMO_CATEGORIES = {
    "alkaloid",
    "alkylating_agent",
    "anthracycline",
    "antimetabolite",
    "platinum_prodrug",
    "purine_analog",
    "taxane",
    "topoisomerase_inhibitor",
    "rna_synthesis_inhibitor",
    "antibody_anthracycline",
    "hypoxic_cytotoxin",
}
# not in therapy categories !!!!!!!!!
HORMONAL_THERAPY_CATEGORIES = {
    "estrogen_receptor_modulator",
    "gnrh_agonist",
    "antiandrogen",
}
#!!!!!!!!!!

IMMUNOTHERAPY_CATEGORIES = {
    "antibody",
    "immunoadjuvant",
    "anti_tumourigenic_cytokine",
    "anti_tumourigenic_cytokine_nucleic_acid",
    "antigen",
    "antigen_nucleic_acid",
    "tumour_necrosis_factor",
}

GENE_THERAPY_CATEGORIES = {
    "nucleic_acid",
}

PHOTOTHERAPY_CATEGORIES = {
    "photosensitizer",
    "photosensitizer_nucleic_acid",
}

RADIOTHERAPY_CATEGORIES = {
    "radioactive_element",
    "boron_neutron_capture_therapy",
}

PHOTOTHERMAL_THERAPY_CATEGORIES = {} # photothermal-specific cargo categories here if present in CARGO_DB

ULTRASOUND_THERAPY_CATEGORIES = {} # add ultrasound-specific cargo categories here if present in CARGO_DB

MAGNETIC_HYPERTHERMIA_CATEGORIES = {} # add magnetic-hyperthermia-specific cargo categories here if present in CARGO_DB


RADIOFREQUENCY_CATEGORIES = {} # add RF-specific cargo categories here if present in CARGO_DB


THERAPY_CATEGORIES = {
    "Chemotherapy": CHEMO_CATEGORIES,
    "Gene therapy": GENE_THERAPY_CATEGORIES,
    "Immunotherapy": IMMUNOTHERAPY_CATEGORIES,
    "Photodynamic therapy": PHOTOTHERAPY_CATEGORIES,
    "Radiotherapy": RADIOTHERAPY_CATEGORIES,
    "Photothermal therapy": PHOTOTHERMAL_THERAPY_CATEGORIES,
    "Ultrasound": ULTRASOUND_THERAPY_CATEGORIES,
    "Magnetic Hyperthermia": MAGNETIC_HYPERTHERMIA_CATEGORIES,
    "Radiofrequency": RADIOFREQUENCY_CATEGORIES,
}

NUCLEIC_DELIVERY_RX = re.compile(
    r"encapsulat|load(?:ed|ing)|deliver|transfect|complex|condens|vaccine|"
    r"LNP|lipoplex|polyplex|N/P|knockdown|knock-down|silenc|therap",
    re.I,
)
GENERIC_NUCLEIC_TERMS = {"siRNA", "mRNA", "miRNA", "shRNA", "plasmid"}

#Mask readout phrases before detecting therapies
NUCLEIC_READOUT_RX = re.compile(
    r"\b(?:m|mi|si|sh|sa|circ)?RNA\s+(?:expression|levels?|transcripts?|abundance|"
    r"quantification|sequencing|seq)\b"
    r"|\b(?:expression|levels?)\s+of\s+(?:\w+\s+)?(?:m|mi|si|sh)?RNA\b"
    r"|\b(?:qRT-?PCR|RT-?qPCR|RT-?PCR|qPCR|western\s+blot\w*|RNA-?seq|"
    r"gene\s+expression|protein\s+expression|downregulat\w+|upregulat\w+|"
    r"RNA\s+extraction|RNA\s+isolation|total\s+RNA)\b",
    re.I,
)


# study strategy 
DIAGNOSIS_KEYWORDS    = ["diagnosis", "diagnostic", "imaging only", "contrast agent", "imaging"]

THERAPY_KEYWORDS    = ["therapy", "treatment", "therapeutic", "therapeutics", "drug delivery",
                    "drug release"]

THERANOSTICS_KEYWORDS = ["theranostic", "theragnosis",
                          "combined imaging and therapy", "dual-function",
                          "image-guided therapy"]
 
# tumor model 
INVIVO_GENERIC_KEYWORDS = [
    "tumor volume", "tumor growth", "tumor regression",
    "PBS control", "treatment group", "body weight loss",
    "in vivo", "mouse model", "mice treated"
]

INVITRO_GENERIC_KEYWORDS = [
    "in vitro", "cell culture", "tissue culture",
    "primary cells", "cell line", "cultured cells",
    "ex vivo", "laboratory assay", "biological assay", 
    "experimental model",
]


XENOGRAFT_KEYWORDS    = [ "human tumor into ", "human cell line into",
                          "human cancer cells into", "cell into", "BALB/c nude mice", "SCID mice"] # MDA-MB-231-BrM brain metastasis model in SCID mice

XENOGRAFT_2ND_PTION    = ["xenograft", "xenografts"] # MDA-MB-231-BrM brain metastasis model in SCID mice

XENOGRAFT_CELL_LINES = [ "MDA-MB-231", "MCF-7"]

ALLOGRAFT_KEYWORDS = ["allograft", "syngeneic", "syngeneic model", "murine tumor"]

# murine cell lines: only evidence of an allograft when used in an animal
ALLOGRAFT_CELL_LINES = ["4T1", "CT26", "B16", "B16F10", "LLC", "E0771"]

INVIVO_CONTEXT_RX = re.compile(
    r"\b(?:mice|mouse|murine|rats?|in\s+vivo|xenograft\w*|tumou?r[-\s]bearing|"
    r"bearing|inject\w+|inoculat\w+|implant\w+|transplant\w+|BALB/c|C57BL/6|nude|SCID)\b",
    re.I,
)

INVITRO_CONTEXT_RX = re.compile(
    r"\b(?:in\s+culture|cultured|cell\s+culture|in\s+vitro|seeded|plated|wells?|"
    r"incubat\w+|cells\s+were\s+(?:grown|maintained|treated)|MTT|viability|uptake)\b",
    re.I,
)

# immune status 
IMMUNOCOMPROMISED_KEYWORDS = [
    "nude mice", "athymic", "immunodeficient",
    "immunocompromised", "NCr nude", "no T cell", "BALB/c nude", "MDA-MB-231-bearing mouse", "MDA-MB-231 bearing mouse"
]
IMMUNOCOMPROMISED_ABBR = [
     "SCID", "NOD/SCID", "NSG", "RAG", #"MDA-MB-231", "MCF-7", FARIA SENTIDO MAS TEM QUE SER REFERIDO DEPOIS P RATINHO SENAO PODE SER SO UM TESTE IN VITRO
]

IMMUNOCOMPETENT_KEYWORDS = [
    "BALB/c mice", "C57BL/6", "immunocompetent", "syngeneic", "intact immune",
    "FVB/N", 
]

IMMUNOCOMPETENT_ABBR = []


ORTHOTOPIC_KEYWORDS = [
    "orthotopic", "orthotopically",
    "mammary fat pad", "mammary fatpad", "mammary pad",
    "fourth mammary", "4th mammary", "inguinal mammary",
    "mammary gland injection", "in situ implantation",
]
ORTHOTOPIC_ABBR = ["MFP", "MFPs"]

HETEROTOPIC_KEYWORDS = [
    "heterotopic", "heterotopically", "ectopic",

    # tumor/model described as subcutaneous
    "subcutaneous tumor", "subcutaneous tumour",
    "subcutaneous xenograft", "subcutaneous model",
    "subcutaneous implantation", "subcutaneously implanted",
    "subcutaneously inoculated", "subcutaneously transplanted",

    # flank always with context
    "right flank", "left flank", "bilateral flank", "both flanks",
    "dorsal flank", "lateral flank", "hind flank", "rear flank",
    "flank region", "flank area", "flank tumor", "flank tumour",
    "flank xenograft", "flank model", "flank injection",
    "in the flank", "into the flank", "on the flank", "of the flank",

    # other typical sites
    "dorsal side", "back of the mice", "dorsal region",
]
HETEROTOPIC_ABBR = ["s.c."] 

CHEMICALLY_INDUCED_WORDS = [
    "chemically induced", "chemically-induced", "chemical carcinogenesis",
    "carcinogen-induced", "carcinogen induced", "induced tumor model",
    "induced tumour model", "urethane-induced"]

VIRUS_INDUCED_WORDS = [
    "virus induced", "virus-induced", "viral-induced", "viral carcinogenesis",
    "oncogenic virus", "viral tumor model", "viral tumour model"]
 

 
# cancer type 
CANCER_TYPE_MAP = {
    "Breast":   ["breast", "4T1", "MCF-7", "MDA-MB", "T47D", "BT-474", "SKBR3",
                  "ZR-75", "SUM149", "SUM159", "HCC1806", "HCC1937", "HCC70",
                  "MDA-MB-231", "MDA-MD-231", "MD-MDB-231", "MDA-MG-231", "MDA-MB-468", "MDA-MB-436", "Hs578T",
                  "BT549", "CAL-51", "TNBC"],}
    #"Lung":     ["lung", "A549", "H460", "LLC", "Lewis lung", "H1299","H1975", "PC9"],
    #"Liver":    ["liver", "hepatocellular", "HCC", "HepG2", "Huh7"],
    #"Brain":    ["brain", "glioma", "glioblastoma", "GBM", "U87", "U251","T98G", "LN229"],
    #"Pancreas": ["pancreas", "pancreatic", "PANC-1", "BxPC-3", "MIA PaCa"],
    #"Ovary":    ["ovary", "ovarian", "SKOV3", "A2780", "ID8", "OVCAR"],
    #"Skin":     ["melanoma", "B16", "A375", "skin", "B16F10"],
    #"Cervix":   ["cervix", "cervical", "HeLa"],
    #"Colon":    ["colon", "colorectal", "HCT116", "SW480", "CT26", "HT-29"],
    #"Prostate": ["prostate", "PC3", "LNCaP", "DU145", "22Rv1"],

 
# breast cancer subtype ─────────────────────────────────────────────────────
BREAST_SUBTYPE_MAP = {
    "Triple-Negative (TNBC)": ["triple-negative", "TNBC", "triple negative",
                                "MDA-MB-231", "MDA-MB-468", "MDA-MB-436",
                                "4T1", "SUM149", "SUM159", "HCC1806",
                                "HCC1937", "HCC70", "BT549", "CAL-51",
                                "Hs578T", "ER-negative PR-negative HER2-negative"],
    "TNBC BL1":               ["BL1", "basal-like 1", "BRCA1-mutated TNBC"],
    "TNBC BL2":               ["BL2", "basal-like 2"],
    "TNBC mesenchymal":       ["mesenchymal TNBC", "MSL", "mesenchymal stem-like"],
    "TNBC immunomodulatory":  ["immunomodulatory TNBC", "IM subtype",
                                "immune-rich TNBC", "TIL-high TNBC"],
    "TNBC LAR":               ["LAR", "luminal androgen receptor", "androgen receptor positive TNBC"],
    "HER2-enriched":          ["HER2-positive", "HER2+", "HER2-enriched",
                                "SKBR3", "BT-474"],
    "Luminal A":              ["Luminal A", "ER-positive", "MCF-7", "T47D"],
    "Luminal B":              ["Luminal B"],
    "metastatic":             ["metastatic", "metastasis", "metastatic TNBC",
                                "brain metastasis", "lung metastasis"],
}
 
# imaging modalities 
IMAGING_MAP = {
    "MRI": {
        "abbrs": ["MRI", "T1", "T2", "T1-weighted", "T2-weighted", "Gd.DOTA.DSA"],
        "keywords": ["magnetic resonance imaging", "relaxivity"]
    },

    "Fluorescence": {
        "abbrs": ["NIRF", "DiI", "DiD", "DiR", "FITC", "Cy5", "Cy7", "CF750.DSA"],
        "keywords": ["fluorescence", "fluorescent", "near-infrared fluorescence", "immunofluorescence"]
    },

    "PET": {
        "abbrs": ["PET", "18F", "64Cu", "89Zr"],
        "keywords": ["positron emission"]
    },

    "CT": {
        "abbrs": ["CT", "µCT"],
        "keywords": ["computed tomography", "X-ray CT", "micro-CT"]
    },

    "Ultrasound": {
        "abbrs": [],
        "keywords": ["ultrasound imaging", "echography", "US imaging"]
    },

    "Photoacoustic": {
        "abbrs": ["PAI", "MSOT"],
        "keywords": ["photoacoustic", "optoacoustic"]
    },

    "Thermal": {
        "abbrs": [],
        "keywords": ["thermal imaging", "infrared thermography", "IR imaging"]
    },

    "Luminescence": {
        "abbrs": ["IVIS", "luciferase"],
        "keywords": ["luminescence", "bioluminescence", "chemiluminescence"]
    },

    "Others": {
        "abbrs": ["SPECT", "99mTc", "111In",],
        "keywords": ["single-photon emission", "radiolabel"]
    },
    "Others":{
        "abbrs": [],
        "keywords": ["cytometry"]
    },
    "Others":{
        "abbrs": [],
        "keywords": ["single-photon emission", "magnetic particle imaging", "magnetoacoustic tomography",
        "optical imaging", "thermoacoustic", "x-ray imaging", "infrared",
        "near-infrared", "raman", "optoacoustic tomography", "mammography"]
    },

}
 
# off-target organs note: hepatic accumulation = liver acc., 
ORGAN_KEYWORDS = [
    "hepatic", "splenic", "liver", "spleen", "kidney", "lung", "heart", "brain",
    "intestine", "stomach", "muscle", "bone marrow", "thymus", "bladder",
    "lymph node", "skin", "ovary", "thyroid gland",
    # Additional common organs / tissues
    "pancreas", "pancreatic",
    "adrenal", "adrenal gland",
    "prostate", "prostatic",
    "testis", "testes", "testicular",
    "uterus", "uterine",
    "cervix", "cervical",
    "vagina", "vaginal",
    "breast", "mammary",
    "esophagus", "esophageal",
    "colon", "colonic",
    "rectum", "rectal",
    "duodenum", "jejunum", "ileum",
    "gallbladder", "biliary", "bile duct",
    "appendix", "appendiceal",
    "tonsil", "tonsillar",
    "salivary gland", "parotid", "submandibular",
    "pituitary", "pituitary gland",
    "pineal",
    "hypothalamus",
    "spinal cord",
    "nerve", "neural",
    "blood", "vascular", "vessel",
    "aorta",
    "vein", "venous",
    "artery", "arterial",
    "peritoneum", "peritoneal",
    "pleura", "pleural",
    "pericardium", "pericardial",
    "diaphragm",
    "fat", "adipose",
    "soft tissue",
    "cartilage",
    "tendon",
    "ligament",
    "joint", "synovial",
    "eye", "ocular", "retina",
    "ear", "otic",
    "nose", "nasal",
    "sinus",
    "pharynx", "larynx", "trachea", "bronchus", "bronchial",

    "tumor", "tumour"
]

 
TUMOR_PATTERNS = r"""
(?:
    (?:reduc(?:e|ed|tion|es)|decreas(?:e|ed|es)|shrink(?:age|ing|es)?)
        \s+(?:in\s+)?tumou?r\s*(?:volume|size)
  | tumou?r\s*(?:volume|size).*?
        (?:reduc(?:e|ed|tion|es)|decreas(?:e|ed|es)|shrink(?:age|ing|es)?)
  | tumou?r.*?(?:shrinkage|regression)
  | tumou?r\s*growth\s*(?:inhibition|inhibited)
  | (?:inhibition|suppression)\s+of\s+tumou?r\s*growth
  | \bTGI\b
  | tumor\s*size\s*(?:reduction|decrease|shrinkage)
  | tumour\s*size\s*(?:reduction|decrease|shrinkage)
  | tumor\s*volume\s*(?:reduction|decrease|shrinkage)
  | tumour\s*volume\s*(?:reduction|decrease|shrinkage)
)
"""


TUMOR_PATTERNS_SIZE_VOLUME = r"""
(?:
    tumou?r\s*size
  | tumou?r\s*volume
  | tumour\s*burden
  | lesion\s*size
  | lesion\s*volume
  | mass\s*size
  | mass\s*volume
  | tumour\s*diameter
  | tumor\s*diameter
  | longest\s*diameter
  | mean\s*tumou?r\s*volume
  | average\s*tumou?r\s*volume
  | final\s*tumou?r\s*volume
  | initial\s*tumou?r\s*volume
)
"""

EE_PATTERNS = r"""
(?:
    encapsulation\s*efficienc(?:y|ies)
  |efficienc(?:y|ies)\s+of\s+encapsulation
  |\bEE\b\s*%?
  |drug\s*loading\s*efficienc(?:y|ies)
  |loading\s*efficienc(?:y|ies)
  |efficienc(?:y|ies)\s+of\s+drug\s*loading
  |\bDL\b\s*%?
  |encapsulation\s*(?:rate|ratio)
  |(?:encapsulation|loading).{0,40}?(?:efficienc(?:y|ies))
  | (?:encapsulated).{0,40}?(?:efficienc(?:y|ies))
  |entrapment\s*efficienc(?:y|ies)
)
"""

DELIVERY_E_KEYWORDS = r"""
(?:delivery\s+efficiency(?:\W+\w+){0,12}?\W+reached
|delivery\s+efficiency(?:\W+\w+){0,10}?\W+was
|delivery\s+efficiency
|cellular\s+uptake
|uptake
|internalization
|transfection\s+efficiency
|transfection
|released)
"""

PART_SIZE = r"""
(?: 
particl(?:e|es)\s+size
|diamete(?:r|rs)
|size(?:s)?
|Dh
|D_h
|Dₕ
|PS
|paricles
|structure
|liposome(?:s)?
|nanoparticle(?:s)?
)
"""

# ---------------------------------------------------------------------------------
# SAMPLE CODES
#
# The old FORMULATION_CODE_PATTERN had no "/" in it, so PC/CNC, DTX/cRGD-PLPs and
# FA/PBAE/Hol-NPs could not match at all, and its two alternatives matched
# "thin-film", "pH-sensitive", "24-well" and "MDA-MB" against a nine-item stoplist.
#
# Candidates are now scored rather than accepted, on signals specific to a sample
# code: a carrier morpheme in the token, a definition in the paper's own brackets, a
# place in a treatment-group list, and repetition. Hard negatives (lipids, cell lines,
# genes, assays, units, suppliers, figure references) are removed; "looks like an
# acronym" is only a penalty, because excluding it costs Doxil, DMAA, VEBIL and LCDs.
# Measured on ten checked papers: 89% recall, about 25 candidates a paper. Precision
# is left to the per-paper LLM call (PromptCreationFormulationList).
# ---------------------------------------------------------------------------------

# ---------------------------------------------------------------- the token shape
# A code is a run of alphanumeric chunks joined by - _ @ / . or +, or a single
# capitalised chunk. Slashes and "@" are the two joins the old pattern lacked.
_CHUNK = r"[A-Za-z0-9α-ω]{1,14}"
_TOKEN = re.compile(rf"(?<![A-Za-z0-9/@-]){_CHUNK}(?:\s?[-_@/+]\s?{_CHUNK}){{0,5}}(?![A-Za-z0-9])")

# A code can be two words: "DMAA LNPs", "NVF Gel", "VEBIL LNP", "blank SLNs".
_CARRIER_WORD = (r"(?:LNPs?|NPs?|SLNs?|NLCs?|MBs?|NCs?|PLPs?|Gels?|Lip|Lipo|"
                 r"[Ll]iposomes?|[Mm]icelles?|[Nn]anoparticles?|[Nn]anocrystals?|"
                 r"[Vv]esicles?|[Ee]xosomes?|[Nn]iosomes?|[Hh]ydrogels?)")
_TOKEN_2WORD = re.compile(rf"(?<![A-Za-z0-9/@-])({_CHUNK}(?:[-_@/+]{_CHUNK}){{0,3}})\s{_CARRIER_WORD}(?![A-Za-z0-9])")

# ---------------------------------------------------------------- carrier morphemes
CARRIER = re.compile(
    r"(?:^|[-_@/+])(?:"
    r"lip|lipo|lips|lipos|liposome|liposomes|"
    r"np|nps|lnp|lnps|sln|slns|nlc|nlcs|mb|mbs|nc|ncs|"
    r"ps|plp|plps|psl|pslr|lr|"
    r"somes|some|vesicle|vesicles|micelle|micelles|gel|gels|"
    r"nanoparticle|nanoparticles|nanocrystal|nanocrystals|"
    r"exo|exos|exosome|emulsion|niosome|polyplex|lipoplex|dendrimer"
    r")(?:$|[-_@/+])", re.IGNORECASE)
CARRIER_SUFFIX = re.compile(r"(?:somes?|lipo?s?|nps?|lnps?|slns?|nlcs?|mbs?|ncs?|gels?|plps?)$",
                            re.IGNORECASE)

# ---------------------------------------------------------------- negative classes
HYPHENATED_ENGLISH = re.compile(
    r"^(?:thin|well|pH|dose|time|size|tumor|tumour|cell|water|freeze|room|long|short|high|low|"
    r"co|non|anti|pre|post|re|un|semi|self|cross|dual|single|multi|sub|super|ultra|nano|micro|"
    r"in|ex|intra|inter|trans|bio|physico|chemo|photo|thermo|hydro|lipo|amphi|mono|di|tri|tetra)"
    r"[-_][a-z]", re.IGNORECASE)
WORDY = re.compile(r"^[a-z]+[-_][a-z]+$")                       # all-lowercase English compound
FIG_REF = re.compile(r"^(?:fig|figs|figure|table|tab|scheme|eq|equation|group|grp|g|day|d|week|w|"
                     r"panel|lane|row|section|step|stage|batch|exp|run|set|no|ref|chapter|"
                     r"supplementary|si|supp)[-_\s.]?\d{0,3}$", re.IGNORECASE)
ROMAN_GROUP = re.compile(r"^(?:group|grp|g)[-_\s]?[ivxIVX]{1,4}$", re.IGNORECASE)
UNIT_LIKE = re.compile(r"^\d|^[\d.]+[-_]|\d+(?:well|h|min|s|nm|mm|cm|ml|ul|mg|kg|mM|uM|nM|rpm|kda|kv|ma)$",
                       re.IGNORECASE)
CELL_LINE = re.compile(
    r"^(?:4T1|MDA[-_]?MB(?:[-_]?\d{3})?|MCF[-_]?7|SK[-_]?BR[-_]?3|SKBR3|BT[-_]?\d{3}|T47D|ZR[-_]?75[-_]?1|"
    r"EMT[-_]?6|E0771|SUM1\d{2}|HCC\d{3,4}|Hs578T|CAL[-_]?51|JIMT[-_]?1|DU4475|CT[-_]?26|HCT[-_]?116|"
    r"HT[-_]?29|B16(?:F10)?|A549|LLC1?|Panc[-_]?1|BxPC[-_]?3|HepG2|Huh[-_]?7|U87(?:MG)?|GL261|PC[-_]?3|"
    r"LNCaP|HeLa|SKOV[-_]?3|A2780|RAW\s?264\.7|CaSki|SiHa|K562|Jurkat|NIH[-_]?3T3|HUVEC|HEK[-_]?293|"
    r"BALB|C57BL|BALB/c|C57BL/6|nude|SCID|NOD/SCID)$", re.IGNORECASE)
LIPID_ISH = re.compile(
    r"^(?:DSPC|DSPE|DOPE|DOTAP|DPPC|DMPC|DOPC|POPC|HSPC|EPC|SPC|MSPC|DPPE|DPPG|DOPG|DSPG|DMPG|POPG|"
    r"DOPS|DPPS|DSPS|CHEMS|DMG|DLin|MC3|SM[-_]?102|ALC[-_]?0\d+|TPGS|PEG|mPEG|DSPE[-_]?PEG.*|"
    r"PEG[-_]?DMG|PEG\d*|cholesterol|chol|lecithin|phosphatidylcholine|TWEEN|SPAN|Brij|Pluronic|"
    r"F127|F68|PBAE|PLGA|PLA|PCL|PEI|GenVoy)(?:[-_].*)?$", re.IGNORECASE)
ASSAY_ISH = re.compile(
    r"^(?:MTT|CCK[-_]?8|SRB|H&E|HE|TUNEL|ELISA|PCR|qPCR|RT[-_]?PCR|WB|FACS|DLS|TEM|SEM|AFM|XRD|DSC|"
    r"FTIR|NMR|HPLC|LC[-_]?MS|GC[-_]?MS|UV[-_]?vis|CLSM|IVIS|ICP[-_]?MS|GPC|PDI|EE|DL|LE|LC|IC50|"
    r"MWCO|MTD|AUC|SD|SEM|ANOVA|FBS|PBS|DMSO|DMEM|RPMI|EDTA|Tris|HEPES|NaCl|KBr|BSA|FITC|DAPI|"
    r"Annexin|Hoechst|LysoTracker|Matrigel|Transwell|X[-_]ray|CO2|N2|O2)(?:[-_].*)?$", re.IGNORECASE)
GENE_ISH = re.compile(r"^(?:MMP[-_]?\d|NF[-_]?k?B|EGFR|HER2|VEGFR?|PI3K|AKT|mTOR|ERK|p53|Bcl[-_]?2|"
                      r"BAX|CD\d+|PD[-_]?L?1|CTLA[-_]?4|TNF|IFN|IL[-_]?\d+|TGF|Ki[-_]?67|ABCG2|"
                      r"BRCA\d?|ALDH|HIF[-_]?1|GAPDH|beta[-_]actin|ACTB)(?:[-_].*)?$", re.IGNORECASE)

# units, ratios and measures written with a slash: w/v, mg/kg, N/P, ug/mL
UNIT_RATIO = re.compile(
    r"^(?:[wvnm]\s?/\s?[wvnm]|[A-Za-z]{0,3}[\u00b5\u03bcu]?[gLlm]{1,3}\s?/\s?[A-Za-z\u00b5\u03bcu]{1,4}"
    r"|N\s?/\s?P|P\s?/\s?N|v\s?/\s?v|w\s?/\s?w|w\s?/\s?v|mol\s?%|wt\s?%)$", re.IGNORECASE)

# A bare acronym with no join character and no carrier morpheme is a technique, a
# pathway or a disease, not a sample: TNBC, TME, MFI, LDH, ATP, FCM, IDO1, DCs.
BARE_ACRONYM = re.compile(r"^[A-Z][A-Za-z]{1,4}\d?s?$")

# A capitalised English word or a supplier name picked up from the Materials section.
CAPITALISED_WORD = re.compile(r"^[A-Z][a-z]{2,}$")
SUPPLIER_ISH = re.compile(
    r"^(?:Sigma|Aldrich|Sigma-Aldrich|Merck|Thermo|Fisher|Invitrogen|Gibco|Roche|Abcam|BioTek|"
    r"Beyotime|Solarbio|Macgene|Wisent|Avanti|Lipoid|NOF|Corning|Millipore|Agilent|Shimadzu|"
    r"Malvern|JEOL|Olympus|Nikon|Zeiss|Leica|Bruker|Waters|PerkinElmer|Mettler|Rigaku|Toledo|"
    r"China|USA|Germany|Japan|Shanghai|Beijing|Xian|Dalian|Shenyang|Switzerland|Austria|"
    r"After|Before|Then|Next|Finally|However|Moreover|Therefore|Briefly|Subsequently|Results|"
    r"Methods|Materials|Discussion|Conclusion|Figure|Table|Control|Saline|Untreated|Some|All|Each)$")

# ---------------------------------------------------------------- context signals
DEFINED_AS = re.compile(r"\(\s*([A-Za-z0-9][A-Za-z0-9α-ω/@+_.\s-]{1,40}?)\s*\)")
GROUP_LIST = re.compile(
    r"(?:divided|randomi[sz]ed|assigned|allocated|grouped)\s+(?:at\s+random\s+)?into[^.]{0,200}"
    r"|(?:treatment\s+)?groups?\s*(?:were|was|:|included|comprised|consisted of)[^.]{0,200}"
    r"|mice\s+(?:were\s+)?(?:treated|injected|administered)\s+with[^.]{0,200}"
    r"|(?:following|these|four|five|six|seven|eight|three|two)\s+groups?\s*:[^.]{0,200}", re.IGNORECASE)
TREATED_WITH = re.compile(
    r"(?:treated|injected|administered|incubated|dosed)\s+with\s+|"
    r"(?:free|blank|empty|bare|unloaded)\s+|"
    r"@|loaded|encapsulat", re.IGNORECASE)


def _is_negative(tok: str) -> bool:
    t = tok.strip()
    if (HYPHENATED_ENGLISH.match(t) or WORDY.match(t) or FIG_REF.match(t) or ROMAN_GROUP.match(t)
            or UNIT_LIKE.match(t) or CELL_LINE.match(t) or LIPID_ISH.match(t) or ASSAY_ISH.match(t)
            or GENE_ISH.match(t) or UNIT_RATIO.match(t) or SUPPLIER_ISH.match(t)
            or len(t) < 2 or t.isdigit()
            or (t.islower() and not re.search(r"[-/@_]", t))):
        return True
    return False


def _weak(tok: str) -> bool:
    """Looks like a technique or a plain word: penalised, never excluded."""
    t = tok.strip()
    if CARRIER.search(t) or CARRIER_SUFFIX.search(t) or re.search(r"[-_@/+]", t):
        return False
    return bool(BARE_ACRONYM.match(t) or CAPITALISED_WORD.match(t))


def _defined_codes(text: str) -> set:
    """Tokens the paper itself puts in brackets: the strongest single signal."""
    out = set()
    for m in DEFINED_AS.finditer(text):
        cand = m.group(1).strip().replace(" ", "")
        if 1 < len(cand) <= 40 and not _is_negative(cand):
            out.add(cand)
    return out


def _group_codes(text: str) -> set:
    """Tokens that appear in a treatment-group enumeration."""
    out = set()
    for m in GROUP_LIST.finditer(text):
        for t in _TOKEN.finditer(m.group(0)):
            tok = t.group(0).replace(" ", "")
            if not _is_negative(tok):
                out.add(tok)
    return out


def score_candidates(text: str) -> List[Tuple[float, str, Dict]]:
    counts = collections.Counter()
    for m in _TOKEN.finditer(text):
        tok = m.group(0).replace(" ", "")
        if not _is_negative(tok):
            counts[tok] += 1
    # "DMAA LNPs", "NVF Gel": a code and a carrier word with a space between them
    two_word = set()
    _HARD = (CELL_LINE, LIPID_ISH, ASSAY_ISH, GENE_ISH, FIG_REF, UNIT_LIKE, UNIT_RATIO, SUPPLIER_ISH)
    _FUNCTION_WORD = re.compile(
        r"^(?:of|the|a|an|and|or|with|in|on|to|for|by|at|from|than|as|is|are|was|were|be|been|"
        r"that|this|these|those|其|all|both|each|other|same|such|free|blank|empty|bare|"
        r"loaded|unloaded|conventional|commercial|respective|corresponding|different|various|"
        r"two|three|four|five|six|seven|eight|nine|ten)$", re.IGNORECASE)
    for m in _TOKEN_2WORD.finditer(text):
        stem = m.group(1)
        if any(rx.match(stem) for rx in _HARD) or _FUNCTION_WORD.match(stem):
            continue
        tok = re.sub(r"\s+", " ", m.group(0)).strip()
        counts[tok] += 1
        two_word.add(tok)

    defined = _defined_codes(text)
    grouped = _group_codes(text)

    scored = []
    for tok, n in counts.items():
        why = {}
        s = 0.0
        if CARRIER.search(tok) or CARRIER_SUFFIX.search(tok) or tok in two_word:
            s += 3.0; why["carrier morpheme"] = True
        if tok in defined:
            s += 3.0; why["defined in brackets"] = True
        if tok in grouped:
            s += 2.5; why["in a treatment-group list"] = True
        if any(c in tok for c in "@/"):
            s += 1.5; why["joined by @ or /"] = True
        if re.search(r"[A-Z]", tok) and re.search(r"[-_@/]", tok):
            s += 0.5; why["capitalised compound"] = True
        s += min(n, 12) * 0.25; why["mentions"] = n
        if n == 1:
            s -= 1.0
        if _weak(tok):
            s -= 2.0; why["bare acronym or plain word"] = True
        scored.append((s, tok, why))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored


def harvest_formulations(text: str, threshold: float = 3.0, limit: int = 40) -> List[str]:
    """The paper's sample codes, best first."""
    return [tok for s, tok, _ in score_candidates(text) if s >= threshold][:limit]


# kept so older callers keep working; the scorer above replaces them
FORMULATION_CODE_PATTERN = _TOKEN
FORMULATION_CODE_STOPLIST = {"DLS", "PDI", "REV", "TEM", "SEM", "EE", "PBS", "NaCl", "DMSO"}


DEFAULT_SUFFIXES = ("ly", "ally", "s", "es", "ed", "ion")


@lru_cache(maxsize=None)
def _compile_word_rx(keyword: str, suffixes: Tuple[str, ...]) -> "re.Pattern":
    kw = re.escape(keyword.strip())
    kw = kw.replace(r"\ ", r"[-\s]+")            # "oral gavage" also matches "oral-gavage"
    suffix_part = "|".join(re.escape(s) for s in sorted(suffixes, key=len, reverse=True))
    suffix_rx = f"(?:{suffix_part})?" if suffixes else ""
    return re.compile(
        r"(?<![A-Za-z0-9])" + kw + suffix_rx + r"(?![A-Za-z0-9])",
        re.IGNORECASE,
    )


# Sentences that report somebody else's results. The main prompt already asks the model
# to ignore these and it does not: four of twelve checked papers had doses, therapies or
# whole formulation rows harvested from discussion sentences about other studies.
#
# A bare citation marker is NOT enough to drop a sentence. Papers cite the source of
# their own doses and protocols inside their own methods: "(10 mg/kg free DTX [27])",
# "OD was measured at 570 nm (Kumar et al., 2018)". Dropping those loses real data.
# So there are two tiers: phrases that report other people's findings are removed, and
# a bare marker only marks the sentence for review.

# Tier 1 - this sentence is about work that is not the authors'.
_OTHER_WORK_STRONG = re.compile(
    r"\b(?:has|have|had)(?:\s+also)?\s+been\s+(?:shown|reported|demonstrated|found|described|used)"
    r"|\b(?:was|were)(?:\s+also)?\s+(?:shown|reported|demonstrated|found)\s+to\b"
    r"|\b(?:studies|reports|works|researchers|groups|authors)\s+(?:have|has|had)\s+"
    r"(?:shown|reported|demonstrated|revealed|found|described)"
    r"|\b(?:previous|prior|recent|earlier|other|several|many|numerous)\s+"
    r"(?:stud|report|work|research|group|author|investigation)"
    r"|\bit\s+(?:has|had|was)\s+been\s+reported"
    r"|\bit\s+was\s+evident\s+that"
    r"|\bfrom\s+the\s+(?:available\s+)?literature"
    r"|\bin\s+the\s+literature\b"
    r"|\bas\s+reported(?:\s+(?:previously|elsewhere|by))?\b"
    r"|\bhas\s+been\s+widely\b"
    r"|\b(?:consistent|in\s+agreement|in\s+line|in\s+accordance)\s+with\s+"
    r"(?:the\s+)?(?:previous|prior|earlier|other|reported|published|literature)"
    r"|\bsimilar\s+to\s+(?:the\s+)?(?:previous|prior|earlier|other|reported|published)"
    r"|\b[A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?\s+et\s+al\.?\s+"
    r"(?:reported|showed|demonstrated|found|evaluated|developed|prepared|observed|used)",
    re.IGNORECASE)

# Tier 2 - a reference to somebody. On its own this only marks the sentence.
_CITATION_MARKER = re.compile(
    r"\[\s*\d+(?:\s*[,\u2013-]\s*\d+)*\s*\]"
    r"|\b[A-Z][a-z]+(?:\s+(?:and|&)\s+[A-Z][a-z]+)?\s+et\s+al\.?"
    r"|\(\s*[A-Z][a-z]+(?:\s+[A-Z]{1,2})?(?:\s+et\s+al\.?)?\s*,?\s*(?:19|20)\d{2}[a-z]?\s*\)")

# The authors' own voice, which outranks everything above in the same sentence.
_OWN_WORK = re.compile(
    r"\b(?:we|our|us)\b"
    r"|\bthis\s+(?:study|work|paper|investigation|research)\b"
    r"|\bthe\s+present\s+(?:study|work|investigation)\b"
    r"|\bherein\b|\bhere\s+we\b|\bin\s+this\s+(?:study|work|paper)\b",
    re.IGNORECASE)

# Known breast-cancer cell lines, so a citing sentence that reports a result in a model
# this paper never used can be removed outright. That is how two CT26 colon-cancer
# dosing arms from other people's papers became rows in a 4T1 breast study.
_CELL_LINE_RX = re.compile(
    r"\b(?:4T1|MDA-?MB-?\d{3}|MCF-?7|SKBR-?3|SK-?BR-?3|BT-?\d{3}|T47D|ZR-?75-?1|EMT-?6|E0771|"
    r"SUM1\d{2}|HCC\d{3,4}|Hs578T|CAL-?51|JIMT-?1|DU4475|CT-?26|HCT-?116|HT-?29|B16(?:F10)?|"
    r"A549|LLC1?|Panc-?1|BxPC-?3|HepG2|Huh-?7|U87(?:MG)?|GL261|PC-?3|LNCaP|HeLa|SKOV-?3|A2780|"
    r"RAW\s?264\.7|CaSki|SiHa|K562|Jurkat)\b", re.IGNORECASE)


# The module's SENTENCE_SPLIT_RX needs three alphanumerics before the full stop, so it
# does not split "...147 nm. Recent studies..." or "...[31]. In Group 3...". Citation
# filtering needs real sentences, or one citing sentence takes the whole paragraph.
_ABBREV = (r"(?<!\bFig)(?<!\bFigs)(?<!\bet\sal)(?<!\be\.g)(?<!\bi\.e)(?<!\bvs)"
           r"(?<!\bapprox)(?<!\bca)(?<!\bcf)(?<!\bno)(?<!\bNo)(?<!\bTab)(?<!\bEq)"
           r"(?<!\bref)(?<!\bRef)(?<!\bDr)(?<!\bMr)(?<!\bSt)(?<!\bApprox)")
# The boundary captures the whitespace between sentences, so a trailing citation marker
# stays with the sentence it belongs to. Wiley and ACS put the marker after the full
# stop ("...yield.[52] Consistent with..."), which a plain [.!?]\s+ split misses.
_SENT_BOUNDARY = re.compile(
    r"(?<=[A-Za-z0-9\)\]%])" + _ABBREV
    + r"(?:[.!?]['\"\)\]]?(?:\[\s*\d+(?:\s*[,\u2013-]\s*\d+)*\s*\])?)(\s+)(?=[A-Z(\[])")


def sentences(text: str) -> List[str]:
    """Sentence split that copes with units, brackets and citation markers."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    out, start = [], 0
    for m in _SENT_BOUNDARY.finditer(text):
        out.append(text[start:m.start(1)].strip())
        start = m.end(1)
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return [x for x in out if x]


# A paragraph that describes how the particles were made. Used to ask the model for a
# lipid composition even when the regex found none: a formulation written only in full
# names ("egg yolk lecithin, cholesterol and DSPE-PEG2000") carries no abbreviation to
# catch, and the LLM lipid step used to be gated on a regex hit.
# --- the five new fields ---------------------------------------------------------
# An ionizable or cationic lipid by name, or the phrase itself.
IONIZABLE_LIPID_RX = re.compile(
    r"\b(?:ionizable|ionisable|cationic)\s+lipid"
    r"|\b(?:DLin-MC3-DMA|DLin-KC2-DMA|SM-102|ALC-0315|C12-200|OF-02|5A2-SC8|CKK-E12|"
    r"DODAP|DODMA|DSDMA|L-319|Lipid\s?H|lipid\s?A9|306Oi10|TT3|93-O17S|9A1P9|"
    r"DOTAP|DOTMA|DDAB|DC-cholesterol|DC-Chol)\b", re.IGNORECASE)

# A PEG-lipid with a percentage attached: "1.5 mol% DMG-PEG2000", "6 % DSPE-PEG2000".
PEG_PCT_RX = re.compile(
    r"(?:\d+(?:\.\d+)?\s*(?:mol\s?%|wt\s?%|%\s?\(?w/w\)?|%)\s*"
    r"(?:(?:of|total|the|combined)\s+){0,3}"
    r"[A-Za-z0-9\-]*(?:PEG|DMG|ALC-0159)[A-Za-z0-9\-]*"
    r"|[A-Za-z0-9\-]*(?:PEG|DMG|ALC-0159)[A-Za-z0-9\-]*\s*(?:at|of|,)?\s*"
    r"\d+(?:\.\d+)?\s*(?:mol\s?%|wt\s?%|%))", re.IGNORECASE)

# How much ligand is on the particle: mol %, molecules or peptides per particle or area.
LIGAND_DENSITY_RX = re.compile(
    r"\b(?:ligand|peptide|antibod(?:y|ies)|aptamer|folate|RGD|ligand)\s+densit"
    r"|\b(?:peptides?|ligands?|antibodies|molecules)\s*(?:/|per)\s*"
    r"(?:liposome|particle|nanoparticle|vesicle|\u00b5m|\u03bcm|nm)"
    r"|\d+(?:\.\d+)?\s*mol\s?%\s*(?:of\s+)?(?:the\s+)?"
    r"(?:peptide|ligand|antibod|folate|RGD|aptamer)"
    r"|\bdegree\s+of\s+(?:conjugation|substitution|functionali[sz]ation)"
    r"|\bgrafting\s+densit", re.IGNORECASE)

# Surfactants and stabilisers by name. They are part of the formulation but are not
# lipids, so lipid_composition misses them: the SLN paper's Brij-58 and Pluronic F-68
# are nowhere in the dataset.
SURFACTANT_RX = re.compile(
    r"\b(?:Pluronic\s*F?-?\s*\d{2,3}|poloxamer\s*\d{3}|Brij\s*-?\s*\d{2,3}|"
    r"Tween\s*-?\s*\d{2}|polysorbate\s*\d{2}|Span\s*-?\s*\d{2}|TPGS|"
    r"vitamin\s*E\s*TPGS|sodium\s+(?:cholate|deoxycholate|taurocholate|dodecyl\s+sulfate)|"
    r"\bSDS\b|\bCTAB\b|Cremophor(?:\s*EL)?|Solutol(?:\s*HS\s*15)?|Kolliphor\s*\w*|"
    r"Labrasol|Transcutol|Gelucire|Capryol|Plurol|Myrj|Eumulgin|"
    r"poly\s?\(?vinyl\s+alcohol\)?|\bPVA\b|polyvinylpyrrolidone|\bPVP\b|"
    r"sodium\s+lauryl\s+sulfate|Triton\s*X-?\s*\d{3}|surfactant|stabili[sz]er|emulsifier)\b",
    re.IGNORECASE)

# The paragraph puts samples side by side, which is where the paper says what separates
# them. Needed so sample_difference is only asked for where an answer can exist.
COMPARISON_CUE_RX = re.compile(
    r"\bcompar(?:ed|ison|ing|able)\b|\bversus\b|\bvs\.?\b"
    r"|\bwhereas\b|\bwhile\b|\bin\s+contrast\b|\bunlike\b|\bhowever\b"
    r"|\brespectively\b|\bboth\b|\beither\b"
    r"|\b(?:higher|lower|greater|smaller|larger|stronger|weaker|better|worse|more|less|"
    r"faster|slower|increased|decreased|reduced|enhanced|improved)\b(?:\s+\w+){0,3}\s+than\b"
    r"|\b(?:modified|decorated|coated|functionali[sz]ed|conjugated|grafted|inserted|"
    r"loaded)\s+with\b|\bwithout\b|\bblank\b|\bunmodified\b|\buntargeted\b"
    r"|\bcorresponding\b|\bcounterpart\b", re.IGNORECASE)

PREPARATION_CUE_RX = re.compile(
    r"\b(?:thin[- ]film hydration|film hydration|lipid film|ethanol injection|"
    r"solvent injection|solvent evaporation|rotary evapor|thin layer|"
    r"microfluidic|ethanol dilution|reverse[- ]phase evaporation|"
    r"freeze[- ]thaw|extrusion|extruded|sonicat|probe[- ]sonic|hydrated with|"
    r"dissolved in (?:chloroform|methanol|dichloromethane|ethanol|CHCl3)|"
    r"were (?:dissolved|mixed|combined) (?:in|with|at)|"
    r"(?:molar|mass|weight|mole) ratio|were prepared by|was prepared by|"
    r"round[- ]bottom flask|organic phase|aqueous phase)\b", re.IGNORECASE)


def _norm_model(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def split_other_work(
    text: str,
    own_models: Optional[List[str]] = None,
) -> Tuple[str, List[str], List[str]]:
    """Split a paragraph by whose experiment each sentence describes.

    Returns (text to extract from, sentences removed, sentences kept but doubtful).

    A sentence is removed when it reports another group's findings, or when it carries
    a reference and names a tumour model this paper does not use.  A sentence that only
    carries a reference is kept and listed as doubtful, because methods sections cite
    the source of their own doses and protocols.
    """
    own = {_norm_model(m) for m in (own_models or [])}
    kept, dropped, doubtful = [], [], []

    for sentence in sentences(text):
        if _OWN_WORK.search(sentence):
            kept.append(sentence)
            continue

        if _OTHER_WORK_STRONG.search(sentence):
            dropped.append(sentence)
            continue

        if _CITATION_MARKER.search(sentence):
            foreign = [m.group(0) for m in _CELL_LINE_RX.finditer(sentence)
                       if own and _norm_model(m.group(0)) not in own]
            if foreign:
                dropped.append(sentence)
            else:
                kept.append(sentence)
                doubtful.append(sentence)
            continue

        kept.append(sentence)

    return " ".join(kept), dropped, doubtful


def mask_other_work(text: str, own_models: Optional[List[str]] = None) -> str:
    """The paragraph with other people's results removed."""
    return split_other_work(text, own_models)[0]


def _mask_readouts(text: str) -> str:
    return NUCLEIC_READOUT_RX.sub(" ", text)

def _has_nucleic_cargo(text: str) -> bool:
    for sentence in _split_sentences(text):
        if (_word_sufix_keyword_match(sentence, list(GENERIC_NUCLEIC_TERMS))
                and NUCLEIC_DELIVERY_RX.search(sentence)):
            return True
    return False

def _word_sufix_keyword_match(
    text: str,
    keywords: List[str],
    suffixes: Tuple[str, ...] = DEFAULT_SUFFIXES,
) -> bool:
    """True if any keyword occurs as a whole word (optionally with an allowed suffix)."""
    for kw in keywords:
        if _compile_word_rx(kw, suffixes).search(text):
            print(f'Match keyword:{kw}')
            return True
    return False

SENTENCE_SPLIT_RX = re.compile(r"(?<=[A-Za-z0-9]{3}[.!?])\s+(?=[A-Z])")

def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in SENTENCE_SPLIT_RX.split(text) if s.strip()]


def lookup_cargo_category(cargo_name: str, cargo_db: dict = CARGO_DB) -> str | None:
    """Deterministic lookup: which CARGO_DB category does this drug belong to?"""
    name_norm = cargo_name.strip().lower()
    for category, members in cargo_db.items():
        for m in members:
            if m.strip().lower() == name_norm:
                return category
    return None



# HELPER FUNCTIONS
def _match_abbreviation(text: str, abbrs: List[str]) -> bool:
    for a in abbrs:
        pattern = r"(?<![A-Za-z0-9])" + re.escape(a) + r"(?![A-Za-z0-9])"
        if re.search(pattern, text):
            print(f'Match abbreviation:{a}')
            return True
    return False

def _first_keyword_match(text: str, keywords: List[str]) -> bool:
    """Return True if any keyword from the list is found in text (case-insensitive)."""
    text_lower = text.lower()

    for kw in keywords:
        if kw.lower() in text_lower:
            print(f"Keyword encontrada: {kw}")
            return True

    return False

def _abr_first_keyword_match(text: str, words: List[str], abbrs: List[str]) -> bool:
    return _first_keyword_match(text, words) or _match_abbreviation(text, abbrs)


def _all_keyword_matches(text: str, keywords: List[str]) -> List[str]:
    """Return all keywords from the list found in text (case-insensitive)."""
    text_lower = text.lower()
    return list({kw for kw in keywords if kw.lower() in text_lower})

def _map_exact_keywords(text: str, mapping: Dict[str, List[str]]) -> Optional[str]:
    """
    Given a dict of {label: [keywords]}, return the first label whose
    keywords are found in text. Returns None if no match.
    """
    for label, keywords in mapping.items():
        if _match_abbreviation(text, keywords):
            return label
    return None

def _map_keywords(text: str, mapping: Dict[str, List[str]]) -> Optional[str]:
    """
    Given a dict of {label: [keywords]}, return the first label whose
    keywords are found in text. Returns None if no match.
    """
    for label, keywords in mapping.items():
        if _first_keyword_match(text, keywords):
            return label
    return None

def _is_excluded(text:str, excluded_phrases: List[str]) -> Optional[str]:
    text_lower = text.lower()
    return any(p in text_lower for p in excluded_phrases)


def _all_map_matches(text: str, mapping: Dict[str, List[str]]) -> List[str]:
    """Return all labels whose keywords are found in text."""
    found = []
    for label, data in mapping.items():
        if _abr_first_keyword_match(text, data["keywords"], data["abbr"]):
            found.append(label)
    return found

def _find_matches_with_positions(text:str, rules_dict: Dict[str, Dict[str, List[str]]]) -> List[Tuple[int, str]]:
    """
    rules_dict = {label: {"keywords": [...], "abbr": [...]}}
    returns: list of (position, label)
    """

    results = []
    text_lower = text.lower()

    for label, rules in rules_dict.items():

        # keywords
        for kw in rules["keywords"]:
            pos = text_lower.find(kw.lower())
            if pos != -1:
                results.append((pos, label))

        # abbreviations (regex for word boundary)
        for ab in rules["abbr"]:
            pattern = r"(?<![A-Za-z0-9])" + re.escape(ab) + r"(?![A-Za-z0-9])"
            match = re.search(pattern, text)
            if match:
                results.append((match.start(), label))

    return results

def _extract_float_near_keyword(text: str, keyword_pattern: str) -> Optional[float]:
    """
    Extract the float whose position is closest to the keyword occurrence in the text.
    Closeness is measured by absolute character distance.
    """
    # Find keyword
    keyword_match = re.search(keyword_pattern, text, re.IGNORECASE)
    if not keyword_match:
        return None

    keyword_pos = keyword_match.start()

    # Find all numbers in text
    number_pattern = r"[-+]?\d*\.?\d+"
    candidates = [(m.start(), m.group()) for m in re.finditer(number_pattern, text)]

    if not candidates:
        return None

    # Pick number closest to keyword position
    closest_value = None
    min_distance = float("inf")

    for pos, num_str in candidates:
        distance = abs(pos - keyword_pos)
        if distance < min_distance:
            min_distance = distance
            try:
                closest_value = float(num_str)
            except ValueError:
                continue

    return closest_value


def _extract_value_unit_closest_to_keyword(
    text: str,
    keyword_pattern: str,
    units: list[str] = None,
    max_distance: int =400
) -> Optional[Tuple[float, Optional[str], Optional[float], Optional[str]]]:
    text = text.replace("−", "-")

    unit_pattern = "|".join(re.escape(u) for u in units)

    unit_matches = list(re.finditer(
        rf"(\d+(?:\.\d+)?)\s*({unit_pattern})",
        text,
        re.IGNORECASE
    ))

    if not unit_matches:
        return None

    kw_matches = list(re.finditer(
        keyword_pattern,
        text,
        re.IGNORECASE | re.VERBOSE
    ))
    print(kw_matches)

    if not kw_matches:
        return None

    best = None
    best_dist = float("inf")

    for kw in kw_matches:
        kw_center = (kw.start() + kw.end()) / 2

        for unit in unit_matches:
            unit_center = (unit.start() + unit.end()) / 2
            dist = abs(unit_center - kw_center)

            if dist < best_dist and dist <= max_distance:
                best_dist = dist
                best = unit

    if best:
        value = float(best.group(1))
        unit = best.group(2)
        return value, None, None, unit

    return None


    # BIOLOGICAL CONTEXT

@staticmethod
def _cell_line_in_vivo(text: str, cell_lines: List[str]) -> bool:
    for sentence in _split_sentences(text):
        if not _match_abbreviation(sentence, cell_lines):
            continue
        if INVITRO_CONTEXT_RX.search(sentence):
            continue                      # "in vitro ... cell lines" -> not an animal model
        if INVIVO_CONTEXT_RX.search(sentence):
            return True
    return False


class NanoparticleExtractor(BaseModel):
    """
    Hybrid extractor: uses keyword search + regex + parsers for ~42 features,
    """
    _errors: List[Dict[str, Any]] = PrivateAttr(default_factory=list)

    # MATERIAL PROPERTIES

    def _extract_type(self, text: str) -> Optional[str]:
        if _first_keyword_match(text, ORGANIC_NP_KEYWORDS):
            return "organic"
        if _first_keyword_match(text, INORGANIC_NP_KEYWORDS):
            return "inorganic"
        return None

    def _extract_subtype(self, text: str) -> Optional[str]:
        # The most specific carrier wins, so SUBTYPE_MAP is walked longest-keyword
        # first: a paper that says both "lipid nanoparticle" and "liposome" is an LNP.
        low = text.lower()
        best, best_len = None, -1
        for subtype, rules in SUBTYPE_MAP.items():
            hit = max((len(k) for k in rules["keywords"] if k.lower() in low), default=-1)
            if hit < 0 and _match_abbreviation(text, rules["abbr"]):
                hit = 0                      # an abbreviation is a weak match
            if hit > best_len:
                best, best_len = subtype, hit
        return best

    def _extract_lamellarity(self, text: str) -> Optional[str]:
        if _abr_first_keyword_match(text, MULTILAMELLAR_KEYWORDS, MULTILAMELLAR_ABBR):
            return "Multilamellar (MLV)"
        if _abr_first_keyword_match(text, UNILAMELLAR_KEYWORDS, UNILAMELLAR_ABBR):
            return "Unilamellar (SUV/LUV)"
        return None
    
    def _extract_charge_group(self) -> Optional[str]:
        
        return None
     
    def _extract_zeta_potential(self, text: str) -> Optional[bool]:
        normalized = (text.replace("±", "+/-").replace("−", "-").replace("–", "-"))
        match = re.search(r"(-?\d+(?:\.\d+)?(?:\s*\+/-\s*\d+(?:\.\d+)?)?)\s*mV", normalized, re.IGNORECASE)
        #print (match.group(0).replace("+/-","±") if match else None)
        return True if match else False
        
    def _extract_size(self, text: str) -> Optional[bool]:
        text = text.replace(':nm','nm')
        result = _extract_value_unit_closest_to_keyword(text, PART_SIZE, ["nm"])
        #result = _extract_value_near_keyword(text, PART_SIZE, ["nm"])
        #print (result)
        return True if result else False 

    def _extract_pdi(self, text: str) -> Optional[bool]:
        PDI = (_extract_float_near_keyword(text, r"PDI|polydispersity index|polydispersity"))
        #print (PDI)
        return True if PDI else False

    def _extract_shape(self, text: str) -> Optional[str]:
        if _match_abbreviation(text, ROD_KEYWORDS):
            return "Rod"
        if _match_abbreviation(text, SPHERE_KEYWORDS):
            return "Sphere"
        if _match_abbreviation(text, DISK_KEYWORDS):
            return "Disk"
        if _match_abbreviation(text, OTHERS_KEYWORDS):
            return "Other"
        
        return None
    
    # SURFACE ENGINEERING

    def _extract_coating_number(self, text: str) -> Optional[str]:
        if _first_keyword_match(text, MULTILAYER_KEYWORDS):
            return "multilayer"
        if _first_keyword_match(text, MONOLAYER_KEYWORDS):
            return "monolayer"
        return None
    
    def _extract_stimulus_responsive(self, text: str) -> Optional[str]:
        result = _map_keywords(text, STIMULUS_MAP)
        return result if result else None

    # The five fields the formulation name cannot give: they live only in the paper's
    # text, so the prompt has to ask for them. Each detector only raises a flag; the
    # value itself comes from the LLM, as with size, zeta and the rest.
    def _extract_ionizable_lipid(self, text: str) -> Optional[bool]:
        return bool(IONIZABLE_LIPID_RX.search(text)) or None

    def _extract_peg_lipid_pct(self, text: str) -> Optional[bool]:
        return bool(PEG_PCT_RX.search(text)) or None

    def _extract_ligand_density(self, text: str) -> Optional[bool]:
        return bool(LIGAND_DENSITY_RX.search(text)) or None

    def _extract_surfactant(self, text: str) -> Optional[bool]:
        return bool(SURFACTANT_RX.search(text)) or None

    def _extract_sample_difference(self, text: str) -> Optional[bool]:
        """True when the paragraph sets named samples against each other."""
        if not COMPARISON_CUE_RX.search(text):
            return None
        # count code-shaped tokens rather than thresholded candidates: the score
        # penalises a token mentioned once, and in a single comparison sentence every
        # code is mentioned once.
        codes = {tok for _, tok, why in score_candidates(text)
                 if why.get("carrier morpheme") or why.get("joined by @ or /")
                 or why.get("capitalised compound") or why.get("defined in brackets")}
        return True if len(codes) >= 2 else None

    def _extract_bioconjugation(self, text: str) -> Optional[bool]:
        if _first_keyword_match(text, COVALENT_KEYWORDS):
            return True
        if _first_keyword_match(text, ELECTROSTATIC_KEYWORDS):
            return True
        return False
    

    def _extract_peg_coat(self, text: str) -> Optional[str]:
        if _first_keyword_match(text, NON_PEG_KEYWORDS):
            return "non-PEGylated"
        if _first_keyword_match(text, PEG_KEYWORDS):
            return "PEGylated"
        return None

    def _extract_targeting_type(self, text: str) -> Optional[str]:
        active = (_word_sufix_keyword_match(text, ACTIVE_TARGETING_KEYWORDS)
            or bool(ACTIVE_LIGAND_RX.search(text))
            or bool(ACTIVE_RECEPTOR_RX.search(text))
        )

        # passive: check sentence by sentence so a negative EPR sentence is ignored
        passive = any(
            _abr_first_keyword_match(s, PASSIVE_TARGETING_KEYWORDS, PASSIVE_TARGETING_ABBR)
            and not EPR_NEGATIVE_RX.search(s)
            for s in _split_sentences(text)
        )

        if active and passive:
            return "active and passive"
        if active:
            return "active"
        if passive:
            return "passive"
        return None

    
    def _extract_lipid_composition(self, text: str) -> Optional[List[str]]:
        NORM_LOWER = {k.lower(): v for k, v in NORMALIZATION_MAP.items()}

        text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
        pattern = r"\b(" + "|".join(map(re.escape, LIPID_KEYWORDS)) + r")" + FUNC_GROUPS + r"\b"
        matches = [m.group(0) for m in re.finditer(pattern, text, re.IGNORECASE)]

        normalized = [NORM_LOWER.get(m.lower(), m) for m in matches]
        normalized = list(dict.fromkeys(normalized))

        for generic, specific_set in GENERIC_TERMS.items():
            if generic in normalized and any(spec in normalized for spec in specific_set):
                normalized.remove(generic)

        return normalized if normalized else None
    

    def _lipid_ratio_construct(self, text: str) -> Optional[Dict]:
        """A ratio whose components are named in the same phrase as the numbers.

        Returns {"names": [...], "ratios": [...]} with the two in one order, or
        None.  Only the names immediately before the numbers are used, so a number
        belonging to a drug or a solvent cannot shift the lipids along.
        """
        lip_rx = re.compile(r"\b(" + "|".join(map(re.escape, LIPID_KEYWORDS)) + r")"
                            + FUNC_GROUPS + r"\b", re.IGNORECASE)
        NORM_LOWER = {k.lower(): v for k, v in NORMALIZATION_MAP.items()}

        for m in _RATIO_RUN.finditer(text):
            if text[:m.start()].rstrip().endswith((":", "/")):
                continue
            values = [float(n) for n in re.split(r"\s*[:/]\s*", m.group())]
            if len(values) < 2 or any(v == 0 for v in values):
                continue
            window = text[max(0, m.start() - 90):m.end() + 90]
            if not _RATIO_CONTEXT_GOOD.search(window) and _RATIO_CONTEXT_BAD.search(window):
                continue

            # the run of component names that ends just before the numbers
            before = text[max(0, m.start() - 260):m.start()]
            names, pos = [], []
            for lm in lip_rx.finditer(before):
                names.append(lm.group(0)); pos.append(lm.start())
            if not names:
                continue
            # keep only the names in the tail of the window, i.e. the list that the
            # numbers belong to: walk back while the gap between names stays small
            keep = [len(names) - 1]
            for i in range(len(names) - 2, -1, -1):
                if pos[i + 1] - pos[i] <= 60:
                    keep.append(i)
                else:
                    break
            keep.reverse()
            picked = [names[i] for i in keep]
            picked = [NORM_LOWER.get(x.lower(), x) for x in picked]
            seen, uniq = set(), []
            for x in picked:
                if x not in seen:
                    seen.add(x); uniq.append(x)
            if len(uniq) != len(values):
                continue                      # counts disagree: refuse, do not guess
            total = sum(values)
            if total == 0:
                continue
            return {"names": uniq, "ratios": [(v / total) * 100 for v in values]}
        return None

    def _extract_lipid_ratio(self, text: str) -> Optional[Dict]:
        """The ratio that belongs to the lipid names, in the names' own order.

        A paragraph usually holds several number:number runs - a solvent mixture, a
        mobile phase, an N/P ratio, an acyl chain - so a run counts only when the
        components it belongs to are named in the same phrase and their count
        matches.  Anything else is refused rather than reported.
        """
        text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
        got = self._lipid_ratio_construct(text)
        return {"ratios": got["ratios"]} if got else None

    def extract_lipid_ratio_named(self, text: str) -> Optional[Dict]:
        """Public: the ratio together with the names it was aligned to."""
        text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
        return self._lipid_ratio_construct(text)

    def _extract_lipid_ratio_units(self, text: str) -> Optional[bool]:
        if self._extract_lipid_ratio(text) == None or len(self._extract_lipid_ratio(text)["ratios"]) != len(self._extract_lipid_composition(text)):
            return False
        return True 

    # DOSING & THERAPY
    def _extract_drug_loading_method(self, text: str) -> Optional[str]:
        for subtype, rules in DRUG_LOADING_MAP.items():
            if _abr_first_keyword_match(text, rules["keywords"], rules["abbr"]):
                return subtype
            return None
    
    def _extract_therapies(self, text: str):
        clean = _mask_readouts(text)
        therapies = []                                   # list keeps order, set does not

        def add(t):
            if t not in therapies:
                therapies.append(t)

        for t in _all_map_matches(clean, THERAPY_MAP):
            add(t)

        if _has_nucleic_cargo(clean):
            add("Gene therapy")

        for category in self.extract_cargo_categories(clean) or []:
            for therapy, cats in THERAPY_CATEGORIES.items():
                if category in cats:
                    if therapy == "Gene therapy" and not _has_nucleic_cargo(clean):
                        continue                         # generic nucleic acid without delivery context
                    add(therapy)

        a, b, c = (therapies + [None, None, None])[:3]
        combined = "Combination therapy" if b else ("Monotherapy" if a else None)
        return a, b, c, combined
    
    def _extract_study_strategy(self, text: str) -> Optional[str]:
        if _word_sufix_keyword_match(text, THERANOSTICS_KEYWORDS):
            return "Theranostics"
        diag = _word_sufix_keyword_match(text, DIAGNOSIS_KEYWORDS)
        
        therapy_a, therapy_b, therapy_c, combined = self._extract_therapies(text)

        ther = _word_sufix_keyword_match(text, THERAPY_KEYWORDS) or therapy_a is not None

        therapy_a, therapy_b, therapy_c, combined = self._extract_therapies(text)

        print("diag:", diag)
        print("therapy_a:", therapy_a)
        print("ther:", ther)

        if diag and ther:
            return "Theranostics"
        if diag:
            return "Diagnosis"
        if ther:
            return "Therapy"
        return None

            
    def _route_window(self, sentence: str, rules: dict, radius: int = 100) -> str:
        """Text around the route keyword/abbreviation, so unrelated clauses don't leak in."""
        for kw in rules["words"] + rules["abbr"]:
            m = re.search(r"(?<![A-Za-z0-9])" + re.escape(kw) + r"(?![A-Za-z0-9])", sentence, re.I)
            if m:
                return sentence[max(0, m.start() - radius): m.end() + radius]
        return sentence


    def _route_sentence_is_valid(self, sentence: str, rules: dict) -> bool:
        words_hit = _word_sufix_keyword_match(sentence, rules["words"])

        if not words_hit:
            dotted = [a for a in rules["abbr"] if "." in a]
            dotted_hit = bool(dotted) and _match_abbreviation(sentence, dotted)
            if not dotted_hit:
                if _is_excluded(sentence, ROUTE_FALSE_POSITIVE_CONTEXT):
                    return False
                if not ROUTE_ADMIN_CONTEXT_RX.search(sentence):
                    return False

        window = self._route_window(sentence, rules)

        # tumour inoculation: cells near the route word, and no strong drug evidence nearby
        has_cells = INOCULATION_RX.search(window) or _match_abbreviation(
            window, XENOGRAFT_CELL_LINES + ALLOGRAFT_CELL_LINES
        ) and re.search(r"\bcells?\b", window, re.I)

        if has_cells and not DRUG_CONTEXT_RX.search(window):
            return False

        return True


    def _find_subroutes(self, text: str) -> List[str]:
        """Subroutes in order of appearance (sentence by sentence), deduplicated."""
        found = []
        false_positives = []

        for sentence in _split_sentences(text):
            for group, routes in ROUTE_GROUPS.items():
                for sub, rules in routes.items():
                    if sub in found:
                        continue

                    # Check keyword match
                    keyword_match = _word_sufix_keyword_match(
                        sentence,
                        rules["words"]
                    )

                    # Check abbreviation match
                    abbreviation_match = _match_abbreviation(
                        sentence,
                        rules["abbr"]
                    )

                    # Example: "% ID" should be considered a false positive
                    if abbreviation_match:
                        for abbr in rules["abbr"]:
                            pattern = r"(?<![A-Za-z0-9])" + re.escape(abbr) + r"(?![A-Za-z0-9])"
                            match = re.search(pattern, sentence)

                            if match:
                                prefix = sentence[:match.start()].rstrip()

                                if prefix.endswith("%"):
                                    false_positives.append(
                                        (sub, abbr, sentence)
                                    )
                                    print(
                                        f'False positive: {abbr} '
                                        f'for subroute {sub}: {sentence}')
                                    abbreviation_match = False
                                break

                    if keyword_match or abbreviation_match:
                        if self._route_sentence_is_valid(sentence, rules):
                            found.append(sub)

        return found

    def _extract_route_subtype(self, text: str) -> Optional[list[str]]:
        subroutes = self._find_subroutes(text)
        return subroutes or None

    def _extract_route(self, text: str) -> Optional[list[str]]:
        subroutes = self._find_subroutes(text)
        groups = [SUBROUTE_TO_GROUP[s] for s in subroutes]   # which dict it came from
        groups = list(dict.fromkeys(groups))
        return groups or None

    def _extract_dose(self, text: str) -> Optional[bool]:
        """
        ParametersParser extracts mg/kg values if you add 'mg/kg' to
        quantity_units in your synthesis_parsing_parameters.json config.
        Fallback: direct regex.
        """
        # Dose por peso corporal (mg/kg, µg/kg, ...)
        if re.search(
            r"\b\d+(?:\.\d+)?\s*(?:mg|µg|μg|ug|g)\s*/\s*kg\b",
            text,
            re.IGNORECASE,
        ):
            return True

        if re.search(
            r"\b\d+(?:\.\d+)?\s*(?:mgkg|µgkg|μgkg|ugkg|gkg)",
            text,
            re.IGNORECASE,
        ):
            return True
        
        # Massa simples, mas NÃO seguida de mL ou L
        if re.search(
            r"\b\d+(?:\.\d+)?\s*(?:mg|µg|μg|ug|g|kg)\b(?!\s*(?:/|\b(?:mL|L)\b))",
            text,
            re.IGNORECASE,
        ):
            return True

        return False
        

    def _extract_dosing_schedule(self, text: str) -> Optional[str]:
        if not self._extract_dose(text):
            return None

        # 1) repeated schedule wins (also catches "single dose each week")
        if SINGLE_BUT_REPEATED_RX.search(text) or any(rx.search(text) for rx in MULTIPLE_RX):
            return "Multiple-dose"

        # 2) only then a true one-time dose
        if _first_keyword_match(text, SINGLE_DOSE_KEYWORDS):
            return "Single Dose"
        return None


    def _extract_tumor_model(self, text: str) -> Optional[str]:
        is_xeno  = (_first_keyword_match(text, XENOGRAFT_KEYWORDS) or _cell_line_in_vivo(text, XENOGRAFT_CELL_LINES))
        is_xeno_2  = _first_keyword_match(text, XENOGRAFT_KEYWORDS)
        is_allo = (_first_keyword_match(text, ALLOGRAFT_KEYWORDS)or _cell_line_in_vivo(text, ALLOGRAFT_CELL_LINES))
        is_ortho = _abr_first_keyword_match(text, ORTHOTOPIC_KEYWORDS, ORTHOTOPIC_ABBR)
        is_heter = _abr_first_keyword_match(text, HETEROTOPIC_KEYWORDS, HETEROTOPIC_ABBR)
        base = "Xenograft" if is_xeno else ("Allograft" if is_allo else "Xenograft" if is_xeno_2 else None)
        if (is_xeno and is_allo) or (is_xeno_2 and is_allo):
            print("ERROR WITH TUMOR MODEL KEYWORDS")
        loc  = "Orthotopic" if is_ortho else ("Heterotopic" if is_heter else None)
        if base and loc:
            return f"{base} {loc}"
        elif base:
            return f"{base}"
        elif loc:
            return f"{loc}"
        elif _first_keyword_match(text, CHEMICALLY_INDUCED_WORDS):
                return "Other"
        elif _first_keyword_match(text, VIRUS_INDUCED_WORDS):
                return "Other"
        #elif _first_keyword_match(text, INVIVO_GENERIC_KEYWORDS):
         #       return "In vivo generic keyword"
        #else: 
        #    if _first_keyword_match(text, INVITRO_GENERIC_KEYWORDS):
                #return "In vitro generic keyword"

    def _extract_immune_status(self, text: str) -> Optional[str]:
        if _abr_first_keyword_match(text, IMMUNOCOMPROMISED_KEYWORDS, IMMUNOCOMPROMISED_ABBR) or _cell_line_in_vivo(text, XENOGRAFT_CELL_LINES):
            return "Immunocompromised"
        if _first_keyword_match(text, IMMUNOCOMPETENT_KEYWORDS) or _cell_line_in_vivo(text, ALLOGRAFT_CELL_LINES):
            return "Immunocompetent"
        return None

    def _extract_cancer_type(self, text: str) -> Optional[str]:
        return _map_exact_keywords(text, CANCER_TYPE_MAP)

    def _extract_breast_subtype(self, text: str) -> Optional[str]:
        return _map_exact_keywords(text, BREAST_SUBTYPE_MAP)

    def _extract_imaging(self, text: str):
        found = []
        for modality, patterns in IMAGING_MAP.items():
            if _abr_first_keyword_match(text, patterns["keywords"], patterns["abbrs"]):
                found.append(modality)

        a = found[0] if len(found) > 0 else None
        b = found[1] if len(found) > 1 else None
        c = found[2] if len(found) > 2 else None

        return a, b, c


    # OUTCOMES

    def _extract_ic50(self, text: str) -> bool:
        return True if re.search(r"IC\s*50|IC₅₀|IC_50", text, re.IGNORECASE) else False

    def _extract_encapsulation_efficiency(self, text: str) ->  Optional[bool]:
        EE = _extract_value_unit_closest_to_keyword(
            text, EE_PATTERNS, ["%"], 200
        )
        #print (EE)
        return True if EE else False 

    
    def _extract_delivery_efficiency(self, text: str) -> Optional[bool]:
        DE = _extract_value_unit_closest_to_keyword(
            text,
            DELIVERY_E_KEYWORDS,
            ["%"])
        #print (DE)
        return True if DE else False

    def _extract_distribution_half_life(self, text: str) -> Optional[bool]:
        DHL= _extract_float_near_keyword(
            text, r"t½α|t1/2α|distribution half.life|alpha half.life"
        )
        #print (DHL)
        return True if DHL else False

    def _extract_circulation_half_life(self, text: str) -> Optional[float]:
        CHL = _extract_float_near_keyword(
            text, r"t½β|t1/2β|circulation half.life|blood circulation.*half|elimination half.life|t1/2|t½"
        )
        #print (CHL)
        return True if CHL else False
    
    def _extract_biodistribution(self, text: str)-> Optional[bool]:
        """
        Returns list of (organ, pct) tuples sorted by % value descending.
        Looks for patterns like 'liver accumulation was 15%' or '20% in spleen'.
        """
        for organ in ORGAN_KEYWORDS:
            # pattern: organ name near a percentage value
            pattern = (
                rf"(?:{organ}).{{0,80}}?(\d+(?:\.\d+)?)\s*%"
                rf"|"
                rf"(\d+(?:\.\d+)?)\s*%.{{0,80}}?(?:{organ})"
            )

            if re.search(pattern, text, re.IGNORECASE):
                return True

        pattern_id = r"%\s*ID(?:\s*/\s*g)?"

        if re.search(pattern_id, text, re.IGNORECASE):
            return True

        return False

    def _extract_tumor_reduction(self, text: str) -> Optional[bool]:
        TVL = _extract_value_unit_closest_to_keyword(
            text,
            TUMOR_PATTERNS,
            ["%"])
        #print (TVL)
        return True if TVL else False
    
    def _extract_tumor_size_volume(self, text: str) -> Optional[bool]:
        if re.search(TUMOR_PATTERNS_SIZE_VOLUME, text, re.IGNORECASE | re.VERBOSE):
            return True
        
        return False
    
    # CARGO

    def extract_cargos(self, text: str) -> list:
        found = []
        for pat, name in COMPILED_MAP:
            if name in found:
                continue
            for m in pat.finditer(text):
                token = m.group(0)
                if token.lower() in CASE_SENSITIVE_ALIASES and not token.isupper():
                    continue
                if name in ASSAY_CARGOS and not _is_loaded(text, m.start(), m.end()):
                    continue
                found.append(name)
                break
        for pat, name in EXACT_CASE_ALIASES:
            if name not in found and pat.search(text):
                found.append(name)
        return found
    
    def cargo_category(self, name: str) -> Optional[str]:
        for cat, vals in CARGO_DB.items():
            if name in vals:
                return cat
        return None

    def extract_cargo_categories(self, text: str) -> Optional[list]:
        cargos_list = self.extract_cargos(text)

        if cargos_list:
            categories = []

            for item in cargos_list:
                c = self.cargo_category(item)
                categories.append(c)

            return categories

        return None
    
    def harvest_formulation_candidates(self, text: str, threshold: float = 3.0) -> list[str]:
        """Possible sample codes, best first. See the SAMPLE CODES block above."""
        return harvest_formulations(text, threshold=threshold)

    def formulation_candidate_scores(self, text: str):
        """The same candidates with their score and the reasons, for debugging."""
        return score_candidates(text)

    def formulation_context(self, text: str) -> dict:
        """What the per-paper sample-code prompt needs beside the candidate list."""
        return {
            "candidates": harvest_formulations(text),
            "defined": sorted(_defined_codes(text)),
            "group_sentences": [m.group(0).strip()[:220] for m in GROUP_LIST.finditer(text)][:6],
        }


    def extract(self, text: str) -> NanoparticleData:
        """ 
        Extract all nanoparticle features from a paper section text.

        Args:
            text:    Relevant paper section text (after paragraph_classifier filtering)
            use_llm: Set False to skip LLM calls (e.g. for testing / fast runs)

        Returns:
            NanoparticleData with all extractable fields populated
        """ 
        therapy_a, therapy_b, therapy_c, combined = self._extract_therapies(text)
        imaging_a, imaging_b, imaging_c = self._extract_imaging(text)


        data = NanoparticleData(
            # Material properties
            type                    = self._extract_type(text),
            subtype                 = self._extract_subtype(text),
            size_nm                 = self._extract_size(text),
            charge_group            = None, #self._extract_charge_group(text),
            shape                   = self._extract_shape(text),
            lamellarity             = self._extract_lamellarity(text),
            zeta_potential_mv       = self._extract_zeta_potential(text),
            pdi                     = self._extract_pdi(text),

            # Surface engineering
            coating_number          = self._extract_coating_number(text),
            lipid_composition       = self._extract_lipid_composition(text),
            lipid_composition_ratio = self._extract_lipid_ratio(text),
            stimulus_responsive     = self._extract_stimulus_responsive(text),
            bioconjugation_nature   = self._extract_bioconjugation(text),
            ionizable_lipid         = self._extract_ionizable_lipid(text),
            peg_lipid_pct           = self._extract_peg_lipid_pct(text),
            ligand_density          = self._extract_ligand_density(text),
            surfactant              = self._extract_surfactant(text),
            sample_difference       = self._extract_sample_difference(text),
            peg_coat                = self._extract_peg_coat(text),
            targeting_type          = self._extract_targeting_type(text),

            # Dosing & therapy
            drug_loading_method     = self._extract_drug_loading_method(text),
            dose_group        = self._extract_dose(text),
            no_days_dosing_grouped  = self._extract_dosing_schedule(text),
            route                   = self._extract_route(text),
            route_subtype           = self._extract_route_subtype(text),
            therapy_a               = therapy_a,
            therapy_b               = therapy_b,
            therapy_c               = therapy_c,
            combined_therapy_grouped= combined,
            study_strategy          = self._extract_study_strategy(text),

            # Biological context
            tumor_model             = self._extract_tumor_model(text),
            immune_status           = self._extract_immune_status(text),
            cancer_type             = self._extract_cancer_type(text),
            breast_cancer_subtype   = self._extract_breast_subtype(text),
            imaging_a               = imaging_a,
            imaging_b               = imaging_b,
            imaging_c               = imaging_c,

            # Outcomes
            ic50                    = self._extract_ic50(text),
            encapsulation_efficiency_pct = self._extract_encapsulation_efficiency(text),
            distribution_half_life_h = self._extract_distribution_half_life(text),
            circulation_half_life_h = self._extract_circulation_half_life(text),
            tumor_reduction = self._extract_tumor_reduction(text),
            tumor_size_or_volume = self._extract_tumor_size_volume(text),
            biodistribution = self._extract_biodistribution(text),
            cargos = self.extract_cargos(text),
            categories_cargos = self.extract_cargo_categories(text),
            formulations = self.harvest_formulation_candidates(text)

        )

        return data

    def extract_from_txt(
        self,
        txt_path: str,
        separator: str = "\n\n",
        save_json: str = None,
    ):
        """
        Apply self.extract() to each paragraph in txt
        Return JSON-ready results only.
        Works whether extract() returns dataclass, dict, or object.
        """

        text = Path(txt_path).read_text(encoding="utf-8", errors="ignore")
        paragraphs = [p.strip() for p in text.split(separator) if p.strip()]

        results = []

        for i, paragraph in enumerate(paragraphs, start=1):
            data = self.extract(paragraph)

            # convert result safely
            if is_dataclass(data):
                extracted = asdict(data)
            elif isinstance(data, dict):
                extracted = data
            else:
                extracted = vars(data)

            results.append({
                "paragraph_id": i,
                "paragraph": paragraph,
                "extracted": extracted
            })

        if save_json:
            with open(save_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

        return results