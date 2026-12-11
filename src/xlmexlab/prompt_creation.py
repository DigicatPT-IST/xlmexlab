from typing import Any, List
from pydantic import BaseModel


DEFAULT_FIELDS = ["parameter_name", "value", "unit", "condition"]


MARKERS = ["circle", "square", "triangle", "inverted triangle", "diamond", "star", "cross", "plus",
           "pentagon", "hexagon", "none"]

# Global two-step screening applied to ALL parameters
GLOBAL_SCREENING = (
    "For each numerical candidate found in the text, apply these two steps:\n"
    "  STEP 1 — Is it introduced by 'X et al.', 'reported', 'showed', 'found', "
    "'according to', or a citation [N]? → DISCARD\n"
    "  STEP 2 — Is it from the authors' own experiment?  → KEEP\n"
    "Only KEPT values are extracted."
)

GLOBAL_NULL_RULE = (
    "- If a parameter is not mentioned, has no numerical value, "
    "or all values were DISCARDED by the screening steps:\n"
    "  <parameter_name> | not_extractable"
)


PARAM_META: dict[str, dict] = {
    "size_nm": {
        "description": "Nanoparticle diameter or size explicitly measured in the study",
        "unit_hint": "nm",
        "specific_format": "size_nm | <value> | <unit> | <sample_code> | <size_type> | <sample_condition>",
        "field_rules": {
            "<value>": "Numeric size exactly as reported (include ranges , intervals and deviations).",
            "<unit>": "Unit exactly as written in text.",
            "<sample_code>": (
                "Identify the sample code (nanoparticle name) associated to the reported size."
                "If no sample code name is specified, write 'not extractable'."
            ),
            "<size_type>": (
                "Type of particle size measurement reported. "
                "Indicate the method used to determine size, such as 'DLS', "
                "'hydrodynamic diameter', 'TEM', 'z-average' "
                "or other explicitly stated measurement type. "
                "Use only values explicitly mentioned in the text; if not specified, write 'not extractable."
            ),
            "<sample_condition>": (
                "State of the sample when the size was measured, as written in the text: e.g. "
                "'freshly prepared', 'before lyophilisation', 'after lyophilisation', 'after reconstitution', "
                "'after 56 days at 10 °C', 'in serum'. This is NOT the measurement technique (that is size_type) "
                "and NOT the preparation method. If not stated, write 'not extractable'."
            ),
    },
        "exclude": [
            "theoretical sizes",
            "expected sizes",
            "pore sizes",
            "filter sizes",
            "instrument limits",
        ],
    },
    # ---------------------------------------------------------------------------
    # The fields the formulation name cannot give. Everything else about a
    # sample can be derived from its code (targeting ligand, label, trigger, blank);
    # these live only in the paper's text, so the prompt has to ask for them.
    # ---------------------------------------------------------------------------
    "ionizable_lipid": {
        "description": (
            "The ionizable or cationic lipid the carrier is built on. This is the lipid "
            "that carries the charge and binds the nucleic acid, not the helper lipid, "
            "not the sterol and not the PEG-lipid"
        ),
        "unit_hint": "-",
        "specific_format": "ionizable_lipid | <lipid_name> | <role> | <sample_code>",
        "field_rules": {
            "<lipid_name>": (
                "The lipid name exactly as written (e.g. DLin-MC3-DMA, SM-102, ALC-0315, "
                "DOTAP, VEBIL). If the paper names a proprietary or in-house lipid, write it "
                "as given."
            ),
            "<role>": (
                "Exactly one of: formulation, comparator. Use 'comparator' when this lipid "
                "belongs to a benchmark or control formulation the authors compare against "
                "(a DLin-MC3-DMA LNP used as the control arm), and 'formulation' when it is "
                "part of the sample the paper is about. If the text does not say, write "
                "'formulation'."
            ),
            "<sample_code>": (
                "The sample this lipid belongs to. If the paper gives one composition for "
                "all samples, write 'all'. If no sample is named, write 'not extractable'."
            ),
        },
        "exclude": [
            "helper or structural lipids (DSPC, DOPE, DSPE, phosphatidylcholine)",
            "cholesterol and other sterols",
            "PEG-lipids",
            "lipids named only in a list of purchased reagents",
        ],
    },
    "peg_lipid_pct": {
        "description": (
            "How much PEG-lipid the formulation contains, as a percentage of the lipid "
            "or of the whole particle"
        ),
        "unit_hint": "mol % or wt %",
        "specific_format": "peg_lipid_pct | <value> | <unit> | <peg_lipid_name> | <sample_code>",
        "field_rules": {
            "<value>": "Numeric percentage exactly as reported.",
            "<unit>": (
                "Exactly as written: 'mol%', 'wt%', '% w/w', '%'. Do not convert between them."
            ),
            "<peg_lipid_name>": (
                "The PEG-lipid the percentage belongs to (DMG-PEG2000, DSPE-PEG2000, "
                "ALC-0159, DSPE-PEG2000-DBCO). When one percentage covers two PEG-lipids "
                "together, give both names separated by ' + ' and report the figure once."
            ),
            "<sample_code>": "As for ionizable_lipid.",
        },
        "exclude": [
            "the PEG molecular weight (2000, 5000) - that is part of the name, not a percentage",
            "percentages of non-PEG lipids",
            "encapsulation efficiency or drug loading percentages",
            "release percentages",
        ],
    },
    "ligand_density": {
        "description": (
            "How much targeting ligand sits on the particle surface: as a molar "
            "percentage, as molecules per particle, or per unit area"
        ),
        "unit_hint": "mol %, molecules/particle or molecules/um2",
        "specific_format": "ligand_density | <value> | <unit> | <ligand_name> | <sample_code>",
        "field_rules": {
            "<value>": "Numeric value exactly as reported.",
            "<unit>": (
                "Exactly as written: 'mol%', 'peptides/liposome', 'peptides/um2', "
                "'molecules per particle', 'ug/mg lipid'. Do not convert."
            ),
            "<ligand_name>": (
                "The ligand the figure belongs to (folate, cRGD, PSA, anti-DR5, a PD-L1 "
                "antagonist peptide, transferrin, an aptamer)."
            ),
            "<sample_code>": (
                "The sample this density belongs to. A paper that compares several "
                "densities gives a different sample code for each, so report one line per "
                "sample rather than one line per ligand."
            ),
        },
        "exclude": [
            "the amount of ligand used during synthesis, unless the text says it is what "
            "ended up on the particle",
            "the drug's loading or encapsulation efficiency",
            "receptor expression levels on cells",
            "antibody concentrations used in staining or western blots",
        ],
    },
            "surfactant": {
        "description": (
            "A surfactant, stabiliser or emulsifier in the formulation. These are part of "
            "what the particle is made of but are not lipids, so the lipid composition "
            "misses them entirely"
        ),
        "unit_hint": "% or mg, as reported",
        "specific_format": "surfactant | <name> | <amount> | <unit> | <sample_code>",
        "field_rules": {
            "<name>": (
                "The surfactant exactly as written: Pluronic F127, Pluronic F-68, poloxamer "
                "188, Brij-58, Tween 80, Tween 20, Span 60, Span 80, TPGS, sodium cholate, "
                "sodium deoxycholate, PVA, Cremophor EL, Solutol HS 15, Labrasol, "
                "Transcutol, Kolliphor, SDS, CTAB, lecithin only when the text calls it a "
                "surfactant rather than a lipid."
            ),
            "<amount>": (
                "The amount or concentration exactly as reported. If none is given, write "
                "'not extractable'."
            ),
            "<unit>": (
                "Exactly as written: '%', '% w/v', '% w/w', 'mg', 'mg/mL'. If no amount is "
                "given, write 'not extractable'."
            ),
            "<sample_code>": (
                "The sample this surfactant belongs to. Write 'all' when one formulation "
                "covers every sample."
            ),
        },
        "exclude": [
            "surfactants used only to wash, lyse, stain or run an assay "
            "(Triton X-100 in a lysis buffer, Tween in a wash buffer, SDS in a gel)",
            "surfactants in a release medium or a dissolution medium",
            "phospholipids, cholesterol and PEG-lipids, which belong to lipid_composition",
        ],
    },
    "sample_difference": {
        "description": (
            "What makes one sample different from the others in the same paper. The samples "
            "usually differ in exactly one feature, and that feature is the point of the "
            "experiment, but the dataset only records the names, so the comparison is lost"
        ),
        "unit_hint": "-",
        "specific_format": (
            "sample_difference | <sample_code> | <compared_with> | <feature> | <detail>"
        ),
        "field_rules": {
            "<sample_code>": "The sample being described, exactly as the paper writes it.",
            "<compared_with>": (
                "The sample it differs from, exactly as the paper writes it. This is normally "
                "the plainest version: the untargeted carrier, the unmodified liposome, the "
                "blank. If the paper compares it with more than one, give the simplest one. "
                "If there is only one sample in the paper, write 'none'."
            ),
            "<feature>": (
                "Exactly one of: targeting_ligand, ligand_density, surfactant, peg, "
                "ionizable_lipid, lipid_composition, lipid_ratio, coating, trigger, cargo, "
                "cargo_amount, preparation_method, size, label, none. "
                "Use 'targeting_ligand' when one sample carries a ligand the other does not "
                "(FA/PBAE/Hol-NPs against PBAE/Hol-NPs). "
                "Use 'ligand_density' when both carry the same ligand at different amounts "
                "(L-pPDL1-9k against L-pPDL1-53k). "
                "Use 'coating' for a shell or corona added around a finished particle "
                "(PC/CNC against CNC, PSA-Lip-HNK against Lip-HNK). "
                "Use 'trigger' for pH, enzyme, redox, light or heat responsiveness present "
                "in one and not the other. "
                "Use 'cargo' when they carry different drugs, and 'cargo_amount' when they "
                "carry the same drug at a different loading. "
                "Use 'lipid_composition' when a lipid is added or swapped (LPC-Lip against "
                "Lip). "
                "Use 'label' for a dye-tagged copy made only for imaging. "
                "Use 'none' when the samples are the same preparation under two names."
            ),
            "<detail>": (
                "One short phrase naming the difference as the text states it: 'folate "
                "conjugated to DSPE-PEG2000', 'protein corona from mouse serum', '10 mol% "
                "peptide instead of 2 mol%', 'LPC inserted into the bilayer', "
                "'beta-glucosidase-responsive'. Do not explain, do not interpret."
            ),
        },
        "exclude": [
            "differences in result rather than in composition (one worked better, one was "
            "taken up more) - this field is about what the samples ARE, not how they behaved",
            "comparisons with formulations from other papers",
            "comparisons between doses or time points of the same sample",
        ],
    },
    "bioconjugation_nature": {
        "description": "Bioconjugation nature",
        "unit_hint": "-",
        "specific_format": "bioconjugation_nature | <nature> | <sample_code>",
    "field_rules": {
        "<nature>": (
            "Exactly one of: covalent, electrostatic, non-covalent. "
            "Use 'covalent' when the text names a covalent bond or coupling chemistry "
            "(e.g. covalently attached, maleimide-thiol, thioether, NHS/EDC amide coupling, "
            "click chemistry, disulfide linkage). "
            "Use 'electrostatic' when attachment relies on opposite charges "
            "(e.g. electrostatically adsorbed/bound, layer-by-layer, polyelectrolyte coating, ionic complexation). "
            "Use 'non-covalent' for other physical attachment that is not charge-based "
            "(e.g. biotin-streptavidin binding, hydrophobic insertion, physical adsorption)."
        ),
        "<sample_code>": (
            "Name of the nanoparticle that carries the attached molecule, exactly as written in the text. "
            "If the text gives no name, write 'not extractable'."
        ),
    },
    "extra_rules": [
        "Extract ONLY if the text states HOW the molecule is attached (the bond, the chemistry or the interaction).",
        "Words such as 'modified', 'functionalized', 'decorated', 'targeted' or 'coated' alone are NOT enough. "
        "Do not guess the nature from the molecule's name (folate, transferrin, antibody...).",
        "One line per different nature/sample_code pair. Do not repeat identical lines.",
        "The examples below only show the format. Never copy their names or values.",
    ],
    "exclude": [
        "electrostatic repulsion or colloidal stability (e.g. 'electrostatic repulsion keeps the particles stable')",
        "self-assembly of lipids or polymers into vesicles",
        "drug or nucleic acid encapsulation/loading into the particle",
        "PEG-lipids simply mixed into the lipid film (no attachment chemistry described)",
        "the word 'non-covalent' must never be labelled 'covalent'",
    ],
    },
    "zeta_potential_mv": {
        "description": "Zeta potential (surface charge)",
        "unit_hint": "mV",
        "specific_format": "zeta_potential_mv | <value> | <unit>",
        "field_rules": {
            "<value>": "Numeric zeta potential exactly as reported.",
            "<unit>": "Unit exactly as written.",
            "<sample_code>": "Drug or sample code (nanoparticle name) associated to the zeta value if explicitly written, if not just left it 'unknown'.",
        },
        "exclude": [
            "predicted charge",
            "theoretical surface charge",
        ],
    },

    "pdi": {
        "description": "Polydispersity index",
        "unit_hint": "dimensionless",
          "specific_format": "pdi | <value> | <methodology> | <sample_code>",
        "field_rules": {
            "<value>": "Numeric PDI exactly as reported.",
            "<methodology>": "Preparation or measurement method associated to the PDI (e.g. REV, Bangham, DLS). Not the sample name.",
            "<sample_code>": "Nanoparticle name the PDI belongs to, exactly as written; if none, write 'not extractable'.",
        },
        "exclude": [],
    },

    "encapsulation_efficiency_pct": {
        "description": "Encapsulation efficiency or EE",
        "unit_hint": "%",
        "specific_format": "encapsulation_efficiency_pct | <value> | <unit> | <sample_code>",
        "field_rules": {
            "<value>": "ONLY the numeric EE (Encapsulation Efficiency) exactly as reported (include the standard deviation if available).",
            "<unit>": "Percentage or unit as written.",
            "<sample_code>": "Drug or sample code (nanoparticle name) if explicitly mentioned.",
        },
        "exclude": [
            "theoretical efficiency",
        ],
    },

    "ic50": {
        "description": "Half-maximal inhibitory concentration",
        "unit_hint": "uM, nM, mg/mL, etc.",
        "specific_format": "ic50 | <value> | <unit> | <sample_code> | <cell_line>",
        "field_rules": {
            "<value>": "Numeric IC50 exactly as reported.",
            "<unit>": "Unit exactly as written.",
            "<sample_code>": " Sample code (nanoparticle name) / drug name only.",
            "<cell_line>": "Cell line used in the experiment if not stated, write 'not extractable'.",
        },
        "exclude": [],
    },

    "distribution_half_life_h": {
        "description": "Distribution half-life (alpha phase)",
        "unit_hint": "h",
        "specific_format": "distribution_half_life_h | <value> | <unit> | <sample_code>",
        "field_rules": {
            "<value>": "Numeric half-life exactly as reported.",
            "<unit>": "Unit in hours or as stated.",
            "<sample_code>": "Sample code (nanoparticle name) associated to the nanoparticle.",
        },
        "exclude": [],
    },

    "circulation_half_life_h": {
        "description": "Circulation / elimination half-life",
        "unit_hint": "h",
        "specific_format": "circulation_half_life_h | <value> | <unit> | <sample_code>",
        "field_rules": {
            "<value>": "Numeric half-life exactly as reported.",
            "<unit>": "Unit as written.",
            "<sample_code>": "Drug studied.",
        },
        "exclude": [],
    },

    "dose_group": {
        "description": "Administered treatment doses from the AUTHORS' OWN experiment only",
        "unit_hint": "as reported",
        "specific_format": "dose_group | <value> | <unit> | <therapeutic_molecule> | <sample_code>",
        "field_rules": {
            "<value>": "Numeric only, exactly as reported. Do NOT include units or route.",
            "<unit>": "Dose unit exactly as written. Valid formats: mg/kg, μg/kg, mg/animal, μg, mg, g, etc.",
            "<therapeutic_molecule>": "Name of the therapeutic molecule or active therapeutic agent administered in the treatment. Use the name explicitly reported in the study. Do NOT substitute the nanoparticle name, carrier, or formulation name unless it is itself the therapeutic agent. If not reported or not identifiable, use null.",
            "<sample_code>": "Sample code (nanoparticle name) actually administered in this study.",
        },
        "exclude": [
            "theoretical doses",
        ],
    },

    "tumor_size_or_volume": {
        "description": "Tumor size or volume",
        "unit_hint": "mm, cm, mm³, mL or as reported",
        "specific_format": "tumor_ size_or_volume | <value> | <unit> | <sample_code> | <state> | <comparasion>",
        "field_rules": {
            "<value>": "Numeric reduction exactly as reported.",
            "<unit>": "mm, cm, mm³, mL or as reported.",
            "<sample_code>": "Drug/sample code (nanoparticle name) or control, if not stated left it 'unknown'.",
            "<state>": "Time associated to the volume or if its control, if not stated left it 'unknown'.",
            "<comparison>": "One of: 'absolute', 'increase', 'decrease'. Use 'increase' or 'decrease' when the value represents a relative change. Use 'absolute' when the reported value is the measured tumor size or volume.",
        },
        "exclude": [
            "predicted inhibition",
        ],
    },

    "tumor_reduction": {
        "description": "Tumor size reduction/ regression",
        "unit_hint": "%",
        "specific_format": "tumor_reduction | <value> | <unit> | <sample_code>",
        "field_rules": {
            "<value>": "Numeric reduction exactly as reported.",
            "<unit>": "Percentage.",
            "<sample_code>": "Drug or sample code (nanoparticle name) associated to the reduction if explicitly written, if not just left it 'unknown'.",
        },
        "exclude": [
            "predicted inhibition",
        ],
    },

    "delivery_efficiency": {
        "description": "Cellular or in-vivo delivery efficiency",
        "unit_hint": "% or fold-change",
        "specific_format": "delivery_efficiency | <value> | <unit> | <condition>",
        "field_rules": {
            "<value>": "Numeric efficiency exactly as reported.",
            "<unit>": "Unit or fold-change exactly as written.",
            "<condition>": "Experimental condition if present.",
        },
        "exclude": [
            "qualitative statements",
        ],
    },

    "biodistribution": {
        "description": "Organ accumulation/ biodistribution/ off-target sites",
        "unit_hint": "%ID, %ID/g, %, etc.",
        "specific_format": "biodistribution | <value> | <unit> | <organ> | <sample_code>",
        "field_rules": {
            "<value>": "Numeric accumulation exactly as reported.",
            "<unit>": "Unit exactly as written.",
            "<organ>": "Organ explicitly mentioned.",
            "<sample_code>":  "Drug/sample code (nanoparticle name) name explicitly associated with the reported biodistribution valueif explicitly written, if not just left it 'unknown'.",

        },
        "exclude": [
            "qualitative targeting",
        ],
    },
}


class PromptCreation(BaseModel):

    def build_extraction_prompt_json(
        self,
        paragraph: str,
        extracted_flags: dict[str, Any],
    ) -> tuple[dict, list[str]]:

        targets = [k for k, v in extracted_flags.items() if v is True]

        if not targets:
            return {}, []

        #  EXPERTISE (system role) 
        expertise = (
            "You are a nanoparticle information-extraction assistant."
            #"You extract data truthfully from scientific text. "
            #"Only extract values explicitly stated as part of the AUTHORS' OWN experiment. "
            #"Do not infer, guess, or hallucinate values."
        )

        # INITIALIZATION 
        initialization = (
            "Only extract values explicitly stated as part of the AUTHORS' OWN experiment."
            "Ignore values mentioned from other studies, literature comparisons, hypotheses, or discussions."
        )

        #  DEFINITIONS 
        definitions: dict[str, str] = {}
        for param in targets:
            meta = PARAM_META[param]
            definitions[param] = (
                f"{meta.get('description', param.replace('_', ' '))}. "
                f"Expected unit: {meta.get('unit_hint', 'as reported')}."
            )

        # OBJECTIVE 
        objective = "Extract ONLY the parameters listed above from the paragraph below."

        # Answer schema construction
        schema_lines: list[str] = []

        # Format per parameter
        override_lines = [
            f"{PARAM_META[param]['specific_format']}"
            for param in targets
            if "specific_format" in PARAM_META.get(param, {})
        ]
        if override_lines:
            schema_lines.append("Format answer:")
            schema_lines.extend(override_lines)

        schema_lines.append("Rules:")
        schema_lines.append("- One line per extracted value, no NOT omit any field of the 'Format answer' given, ALWAYS include the parameter name.")
        schema_lines.append(
            "- For each numerical candidate found in the text, apply these two steps:\n"
            "  STEP 1 \u2014 Is it introduced by 'X et al.', 'reported', 'showed', 'found', "
            "'according to', or a citation [N]? \u2192 DISCARD\n"
            "  STEP 2 \u2014 Is it from the authors' own experiment? \u2192 KEEP\n"
            "  Only KEPT values are extracted."
        )

        # Per-parameter field rules and exclusions (format/parsing only)
        for param in targets:
            meta = PARAM_META[param]
            if "field_rules" in meta:
                schema_lines.append(f"- Field rules for {param}:")
                for field, rule in meta["field_rules"].items():
                    schema_lines.append(f"  - {field}: {rule}")
            if "exclude" in meta:
                schema_lines.append(f"- Do NOT extract for {param}:")
                for ex in meta["exclude"]:
                    schema_lines.append(f"  - {ex}")

        # Global null rule
        schema_lines.append(GLOBAL_NULL_RULE)

        answer_schema: dict[str, str] = {
            "Format answer (include always all fields)": "\n".join(schema_lines),
        }

        # Conclusions
        conclusion = "Return ONLY the extraction lines. No explanations, headers, or comments."

        prompt_json = {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": definitions,
            "objective": objective,
            "answer_schema": answer_schema,
            "conclusion": conclusion,
        }

        return prompt_json, targets
    
class PromptCreationSchedule(BaseModel):

    def build_extraction_prompt_json(
        self,
        sample_codes: list[str],
    ) -> tuple[dict, list[str]]:
        
        expertise = (
            "You are an expert assistant for extracting dosing schedule information from scientific text."
        )
        # INITIALIZATION 
        initialization = (
            "Given this text, for each drug below, what is the dosing schedule?"
        )

        #  DEFINITIONS 
        definitions: dict[str, str] = {}

        # OBJECTIVE 
        objective = "Only answer with: single_dose, multi_dose, or unknown."

        # Answer schema construction
        schema_lines: list[str] = []

        schema_lines.append(
            "Rules:\n"
            "Use ONLY explicit frequency words ('every X days', 'each week', 'per week', 'weekly', "
            "'twice', 'q.d.', 'BID', 'once', 'single dose', etc).\n"
            "IMPORTANT: 'a single dose each/per/every <day|week|month>' means ONE dose per administration "
            "repeated at an interval -> multi_dose. "
            "Use single_dose ONLY if the drug is administered one time in total.\n"
            "Do NOT use timing words ('prior to', '15 min before', 'day 0', 'for X days') as evidence.\n"
            "Format: <sample_codes> | <schedule>\n"
            "Drug names: " + ", ".join(sample_codes)
        )

        answer_schema: dict[str, str] = {
            "Format": "\n".join(schema_lines),
        }

        # Conclusions
        conclusion = "Return ONLY the extraction lines. No explanations, headers, or comments."

        prompt_json = {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": definitions,
            "objective": objective,
            "answer_schema": answer_schema,
            "conclusion": conclusion,
        }

        return prompt_json
    

class PromptCreationLipidComposition(BaseModel):

    def build_extraction_prompt_json(self, lipids_found: list[str]) -> dict:

        expertise = (
            "You are an expert in liposome and lipid-nanoparticle formulation chemistry."
        )

        initialization = ("Read the paragraph and list the lipid components it explicitly names.")

        objective = ("Extract every explicitly named lipid component, using short names when the text provides them.")


        schema_lines = [
            "A LIPID is a membrane/vesicle-forming or lipid-anchored component: "
            "phospholipids, sterols (cholesterol), sphingolipids, PEG-lipids, "
            "cationic/ionizable lipids, and lipid-anchored conjugates (e.g. DSA conjugates).",
            "NOT lipids (never output): drugs/cargo, fluorescent dyes or probes "
            "(DiR, DiI, DiD, DiO, coumarin-6/C6, FITC, Cy5, Cy7), sugars (dextrose, glucose, sucrose), "
            "salts, buffers, solvents (chloroform, ethanol, water), proteins, "
            "and non-lipid polymers (PLGA, chitosan).",
            "NAMING RULE: if the text gives an abbreviation for a lipid, output ONLY the abbreviation "
            "(e.g. 'Dipalmitoylphosphatidylcholine (DPPC)' -> DPPC). "
            "If no abbreviation is given, output the name exactly as written.",
            "Do not invent names. One per line, each once, no bullets, no parentheses, no explanations.",
            "If there are no lipids, output exactly: none",
        ]

        conclusions = "\n".join([
        "Return ONLY the extracted lipid names, one per line or: none."
        ])

        return {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": {},
            "objective": objective,
            "answer_schema": {"Format": "\n".join(schema_lines)},
            "conclusion": conclusions,
        }
    
class PromptCreationLoadStatus(BaseModel):

    def build_extraction_prompt_json(self, size_entries: list[dict]) -> dict:
        expertise = (
            "You are an expert assistant for determining the loading status of "
            "nanoparticle sample_codes described in scientific text."
        )
        initialization = (
            "Read the paragraph carefully."
        )
        objective = "Only define each sample_code as loaded, unloaded, or unknown using the rules below."

        entries_str = "\n".join(
            f"- size={e.get('value')} {e.get('unit')}, drug={e.get('sample_code') or '(none)'}"
            for e in size_entries
        )

        schema_lines = [
            "Rules:",
            "- Use 'loaded' ONLY if the same sentence (or its immediate clause) explicitly "
            "states the particle is loaded/encapsulated/incorporated with a drug or cargo.",
            "- Use 'unloaded' ONLY if the same sentence (or its immediate clause) explicitly "
            "states the particle is 'blank', 'empty', 'unloaded', or 'control'.",
            "- Do NOT infer loading status from sample_code codes "
            "mentioned earlier in the text unless that code or its explicit label is used "
            "in the same sentence as this size value.",
            "- Do NOT assume a value belongs to a different sample_code just because a "
            "different preparation method (e.g. a different technique) is mentioned.",
            "- If unsure, answer 'unknown'.",
            "Format: <size_value> | <unit> | <status>",
            "Size values to classify:",
            entries_str,
        ]

        return {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": {},
            "objective": objective,
            "answer_schema": {"Format": "\n".join(schema_lines)},
            "conclusion": "Return ONLY the classification lines. No explanations, headers, or comments.",
        }
    
class PromptCreationLipidRatioUnits(BaseModel):

    def build_extraction_prompt_json(self, ratio_entries: list[dict]) -> dict:
        expertise = (
            "You are an expert assistant for identifying the quantification type "
            "of lipid composition ratios in nanoparticle sample_codes."
        )

        entries_str = "\n".join(
            f"- {e.get('lipid')}: {e.get('ratio')}"
            for e in ratio_entries
        )

        initialization = (
            "The following lipid:ratio pairs were already identified in the text below:\n"
            + entries_str
        )

        objective = (
            "For the lipids ratio listed above, determine the quantification type "
            "explicitly used in the text (e.g. molar ratio, mol%, weight ratio, w/w, v/v)."
        )

        schema_lines = [
            "Format answer: lipid_composition_ratio_units | <quantification_type>",
            "Rules:",
            "- Use the quantification type EXACTLY as stated in the text near that ratio "
            "(e.g. 'mol%', 'molar ratio', 'w/w', 'weight ratio').",
            "- Do NOT infer or guess a unit; only use what is explicitly written.",
            "- If no quantification type is not explicit just write 'lipid_composition_ratio_units | unknown'."
        ]

        return {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": {},
            "objective": objective,
            "answer_schema": {"Format": "\n".join(schema_lines)},
            "conclusion": "Return ONLY the extraction line using the given format. No explanations, headers, or comments.",
        }


class PromptCreationFormulationRegistry(BaseModel):

    def build_extraction_prompt_json(
        self,
        candidate_codes: list[str],
        known_aliases: dict[str, str] | None = None,   # e.g. {"DTX": "Docetaxel", "GEM": "Gemcitabine"}
    ) -> dict:
        expertise = "You are an expert assistant for identifying nanoparticle sample codes and their cargo."

        init = "Candidate sample codes found by a first-pass scan: " + ", ".join(candidate_codes)
        if known_aliases:
            init += (
                "\nKnown abbreviation dictionary (the ONLY allowed abbreviation expansions): "
                + "; ".join(f"{k} = {v}" for k, v in known_aliases.items())
            )

        objective = (
            "For each candidate that is a real nanoparticle/liposome sample code, report its cargo "
            "and whether it is loaded or unloaded, using ONLY what the text or the dictionary states."
        )

        schema_lines = [
            "Format: <sample_code> | <cargo> | <loaded/unloaded/unknown>",
            "Rules:",
            "- <cargo> = the active drug, nucleic acid or protein encapsulated/loaded in the particle.",
            "- <cargo> must be written in the text, or come from the abbreviation dictionary above. "
            "NEVER expand an abbreviation from your own knowledge.",
            "- If the cargo is not explicitly stated or in the dictionary, write: not_extractable",
            "- If the text says the particle has no cargo (blank/empty), write: none",
            "- Polymers (e.g. PLGA, PLA, PEG), lipids, surfactants (Poloxamer, Tween), solvents, buffers, cryoprotectants and replaced "
            "components are NEVER cargo.",
            "- Use 'unknown' for load status when the text does not state it.",
            "- Skip candidates that are not sample codes (methods, units, generic abbreviations).",
            "- One line per sample code. If none are valid, answer exactly: none",
            "Example:",
            "  Text: '...X-CLs were prepared... ' with no definition of X",
            "  Output: X-CLs | not_extractable | unknown",
        ]

        return {
            "expertise": expertise,
            "initialization": init,
            "definitions": {},
            "objective": objective,
            "answer_schema": {"Format": "\n".join(schema_lines)},
            "conclusion": "Return ONLY the lines. No explanations.",
        }


class PromptCreationCargoCategoryCheck(BaseModel):

    def build_extraction_prompt_json(
        self,
        unmatched_cargos: list[str],
        known_categories: list[str],
        contexts: dict[str, str] | None = None,
    ) -> dict:
        expertise = (
            "You are an expert pharmacology assistant classifying therapeutic "
            "compounds into drug class categories."
        )
        # The name alone is not enough to classify: 132 of 884 names came back with two
        # or more categories and 364 were called both a drug and not a drug, because the
        # model only ever saw the string. The sentence the name was found in decides
        # whether "Glutathione" is a loaded cargo or a buffer component.
        if contexts:
            lines = []
            for name in unmatched_cargos:
                sentence = (contexts.get(name) or "").strip()
                lines.append(f"- {name}" + (f"  ||  found in: \"{sentence}\"" if sentence else ""))
            initialization = (
                "The following candidate drug/cargo names were found in the text but "
                "are NOT present in our reference database. Each is given with the "
                "sentence it was found in:\n" + "\n".join(lines)
            )
        else:
            initialization = (
                "The following candidate drug/cargo names were found in the text but "
                "are NOT present in our reference database:\n"
                + ", ".join(unmatched_cargos)
            )
        objective = (
            "For each name, determine if it is a real therapeutic compound, drug, "
            "or biologically active cargo (not a lipid, buffer, or excipient). "
            "If so, assign the closest matching category from the list below, or "
            "'new_category' if none fit well. If it is NOT a real drug/cargo, mark it 'not_a_drug'."
        )
        schema_lines = [
            "Known categories: " + ", ".join(known_categories),
            "Format: <name> | <is_drug: yes/no> | <category_or_new_category_or_not_applicable>",
            "Rules:",
            "- One line per name, in the same order given.",
            "- Do not invent a name not in the input list.",
            "- Judge each name by the sentence it was found in, not by the name alone.",
            "- A targeting ligand, antibody, receptor or peptide that directs the carrier "
            "is NOT the cargo: mark it 'not_a_drug'.",
            "- A fluorescent dye or imaging label (DiR, DiD, Cy5, FITC, ICG, coumarin-6, "
            "luciferin) is NOT a drug: mark it 'not_a_drug'.",
            "- A lab reagent, buffer, stain or assay enzyme counts as cargo only if the "
            "sentence says it was loaded, encapsulated or co-delivered.",
            "- The formulation's own name or code is not a drug: a name that is the "
            "carrier plus the drug (for example 'DR5-DAPT' or 'Dox@Lip') is 'not_a_drug'; "
            "only the drug part is.",
        ]
        return {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": {},
            "objective": objective,
            "answer_schema": {"Format": "\n".join(schema_lines)},
            "conclusion": "Return ONLY the extraction lines. No explanations, headers, or comments.",
        }


class PromptCreationLipidRatio(BaseModel):

    def build_extraction_prompt_json(self, lipids_found: list[str]) -> dict:
        expertise = (
            "You are an expert assistant for extracting lipid composition ratios "
            "from nanoparticle sample_code descriptions in scientific text."
        )

        initialization = (
            "The following lipids were already identified in the text below:\n"
            + ", ".join(lipids_found)
        )

        objective = (
            "For each lipid listed above, extract the numeric ratio or percentage "
            "explicitly stated in the text for that lipid in the sample_code composition. "
            "Only extract ratios that are explicitly written — do not calculate or infer."
        )

        schema_lines = [
            "Format: lipid_composition_ratio | <lipid_name> | <ratio_value>",
            "Rules:",
            "- One line per lipid.",
            "- <lipid_name>: exactly as given in the list above.",
            "- <ratio_value>: numeric value only, exactly as written in text "
            "(e.g. 75, 20.5, 5). Do not include units or symbols.",
            "- If no ratio is explicitly stated for a given lipid, write: "
            "lipid_composition_ratio | <lipid_name> | not_extractable",
            "- If NO ratios at all are stated for any lipid in the text, answer exactly: "
            "lipid_composition_ratio | not_extractable",
        ]

        return {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": {},
            "objective": objective,
            "answer_schema": {"Format": "\n".join(schema_lines)},
            "conclusion": "Return ONLY the extraction lines. No explanations, headers, or comments.",
        }


# -------------------------------------------------------------------------------
# Sample codes are a paper-level fact, so they are resolved once per paper rather
# than once per paragraph. harvest_formulation_candidates in nanoparticle_paragraph
# is tuned for recall (89% on ten checked papers, about 25 candidates a paper);
# this prompt does the pruning, with the paper's own definitions, its treatment-group
# sentences and its figure-legend series in front of the model.
# -------------------------------------------------------------------------------
class PromptCreationFormulationList(BaseModel):

    def build_extraction_prompt_json(
        self,
        candidates: list[str],
        definitions: dict[str, str] | None = None,
        group_sentences: list[str] | None = None,
        legend_series: list[str] | None = None,
        known_drugs: list[str] | None = None,
        known_lipids: list[str] | None = None,
    ) -> dict:
        expertise = (
            "You are reading one research paper about drug-delivery nanoparticles. "
            "Your job is to list the samples the authors actually made and tested."
        )

        blocks = ["Candidate codes found in the text, most likely first:",
                  ", ".join(candidates)]
        if definitions:
            blocks.append("\nAbbreviations the paper defines itself:")
            blocks += [f"- {abbr} = {full}" for abbr, full in definitions.items()]
        if group_sentences:
            blocks.append("\nSentences that list the treatment groups:")
            blocks += [f"- {s}" for s in group_sentences[:6]]
        if legend_series:
            blocks.append("\nSeries names read from the figures:")
            blocks.append(", ".join(legend_series))
        if known_drugs:
            blocks.append("\nDrugs already identified in this paper: " + ", ".join(known_drugs))
        if known_lipids:
            blocks.append("\nLipids already identified in this paper: " + ", ".join(known_lipids))
        initialization = "\n".join(blocks)

        objective = (
            "Decide which candidates are SAMPLES: a physical preparation the authors "
            "made, administered or measured, and that could be a row in a dataset of "
            "nanoparticle formulations. Keep the spelling the paper uses."
        )

        schema_lines = [
            "Format: <code> | <kind> | <carrier_or_none> | <cargo_or_none>",
            "",
            "<kind> is exactly one of:",
            "  nanoparticle   - a carrier, loaded or not (Dox@CDsomes, cRGD-PLPs, LPC-Lip)",
            "  free_drug      - the drug given without a carrier (free HNK, Ola, free DiR)",
            "  control        - saline, PBS, untreated, sham, vehicle",
            "  probe          - a labelled version made only for imaging (Cy5.5-, DiR-, FITC-)",
            "  not_a_sample   - everything else",
            "",
            "Rules:",
            "- One line per candidate, in the order given. Do not invent a code.",
            "- A LIPID or an excipient is not a sample: DSPE-PEG2000, DOTAP, cholesterol,",
            "  Pluronic F127 are ingredients. Mark them not_a_sample.",
            "- A DRUG on its own is free_drug only if the paper gave it without a carrier;",
            "  otherwise the drug name alone is not_a_sample.",
            "- A CELL LINE, mouse strain, gene, protein, pathway, antibody, stain, assay,",
            "  instrument, supplier, unit or buffer is not_a_sample.",
            "- A FIGURE, TABLE or GROUP reference (Fig. 2, Table 1, Group III) is not_a_sample.",
            "- A TECHNIQUE or a method name (thin-film hydration, solvent injection,",
            "  pH-gradient diffusion) is not_a_sample, even when the paper compares them.",
            "- A LABELLED COPY of a sample (Cy5.5-labelled X, DiR-X, FITC-X) is a probe, and",
            "  <carrier_or_none> must name the sample it is a copy of, so the two can be",
            "  joined later instead of becoming separate rows.",
            "- A code with a TRIGGER attached (X + laser, X + NIR, X + irradiation) is the",
            "  same sample as X: report X once, not the variant.",
            "- A BLANK or EMPTY carrier is a nanoparticle with cargo 'none'.",
            "- If two candidates are the same sample spelled differently (SLN and SLNs,",
            "  Lip-HNK and HNK-loaded liposomes), keep the spelling the paper uses most and",
            "  mark the other not_a_sample.",
            "- <carrier_or_none>: the carrier part of the code, or the parent sample for a",
            "  probe, or 'none'.",
            "- <cargo_or_none>: the drug or nucleic acid the sample carries, or 'none'.",
        ]

        return {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": {},
            "objective": objective,
            "answer_schema": {"Format": "\n".join(schema_lines)},
            "conclusion": "Return ONLY the lines. No explanations, headers or comments.",
        }


class PromptCreationIsGraphPrompt(BaseModel):

    def build_is_graph_prompt_json(self) -> dict:
        expertise = (
            "You are an expert on scientific charts."
        )

        initialization = ""

        objective = (
            "Determine whether the image contains a scientific chart about biodistribution (%ID/g) or tumour volume/size."
        )

        schema = "<YES or NO>"

        rules = [
            "STEP 1: Examine the image carefully to identify if it contains a chart or graph (if it does not contain a chart or graph, answer NO).",
            "STEP 2: If a chart is present, determine if it is specifically about biodistribution (%ID/g) or tumour volume/size.(OnlyYES if it is about biodistribution or tumour volume/size, otherwise NO).",
            "Use the axis labels, units, title, legend, and visible chart content to determine the subject.",
            "If the subject cannot be determined confidently, answer NO.",
        ]

        return {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": {
    "biodistribution": "A chart showing the distribution or accumulation of a substance, drug, tracer, nanoparticle, or other agent in tissues or organs, typically reported as %ID/g, %ID, or a closely related biodistribution measurement.",
    "tumour_volume_size": "A chart showing tumour volume, tumour size, tumour growth, or changes in tumour dimensions over time or between treatment groups.",
  },
            "objective": objective,
            "answer_schema": {
                "Format": schema,
                "Rules": "\n".join(f"- {r}" for r in rules),
            },
            "conclusion": (
                "Return ONLY the word YES or NO. "
                "Do not include explanations, markdown, headers, or comments."
            ),
        }


class PromptCreationImageKeys(BaseModel):

    def build_extraction_prompt_json(self) -> dict:
            expertise = (
                "You are an expert assistant for extracting structured information from scientific graphs. "
                "You copy text character by character and report colours as measured from the pixels."
            )

            initialization = (
                "Look at the whole figure first: the axes, their tick labels, the axis titles and the legend. "
                "Ignore any inset (a small plot drawn inside the main plot) and any panel letter (a, b, A, B)."
            )

            objective = (
                "Extract the x-axis title, every x-axis tick label, the y-axis title, every y-axis tick label, "
                "and one entry per legend item with its exact name, colour, marker and line style."
            )

            schema = """X_AXIS: <x-axis title>
    X_TICKS: [tick1, tick2, ...]

    Y_AXIS: <y-axis title>
    Y_TICKS: [tick1, tick2, ...]

    SERIES:
    - name: <legend text 1> | color: <#RRGGBB (colour name)> | marker: <marker> | line: <solid/dashed/dotted/none>
    - name: <legend text 2> | color: <#RRGGBB (colour name)> | marker: <marker> | line: <solid/dashed/dotted/none>"""

            rules = [
                # titles and ticks
                "Copy every title and label exactly as printed: same letters, capitals, spaces, symbols and units.",
                "Units are written as in the figure, e.g. %ID/g, %ID, mm³, µg/mL, µM, h, d. "
                "Biodistribution units are %ID/g (percent injected dose per gram): never drop the letter I.",
                "List every visible tick label in order: left-to-right for x, bottom-to-top for y.",
                "Separate tick labels with a comma followed by a space: [0, 10, 20].",
                "Write powers of ten as 10^k: 10^-2, 10^-1, 10^0, 10^1. Write 2×10^3 as 2×10^3.",
                "If a comma is used as a thousands separator, remove it: 1,100 -> 1100, 10,000 -> 10000.",
                "If a comma is used as a decimal separator, write a point: 1,5 -> 1.5.",
                "Decide thousands vs decimal from the progression of the other tick labels on the same axis.",
                "For a categorical x axis (bar charts), the x ticks are the category names under the bars.",
                # legend / series
                "SERIES has one line per legend entry, in the order of the legend (top-to-bottom, then left-to-right).",
                "The series name is the legend text copied character by character: keep hyphens, slashes, '@', '+', "
                "parentheses, Greek letters (α, β, µ) and sub/superscripts (write them as plain characters, e.g. "
                "DSPE-PEG2000, Cy5.5, 5-FU, GEM@LNP). Never translate, shorten, correct or complete a name.",
                "Do not create series from x-axis categories, axis titles, insets or panel labels.",
                "If the chart has NO legend (a single unnamed series), write exactly one line: "
                "- name: NO_LEGEND | color: ... | marker: ... | line: ...",
                # appearance
                "color: look at the pixels of the legend symbol (or of the data if there is no legend) and give the "
                "colour as a hex code followed by its name in brackets, e.g. #215968 (dark teal), #C0504D (dark red), "
                "#9BBB59 (light green). Measure the colour you see; do not use the standard code of a colour name.",
                "Black, gray and white series: #000000 (black), #7F7F7F (gray) ...",
                "For bars, the colour is the fill colour of the bar, not its outline.",
                "marker: one of " + ", ".join(MARKERS) + ". "
                "A square rotated 45° is a diamond; a triangle pointing down is an inverted triangle; "
                "a five-pointed shape is a star. Bars have marker none.",
                "line: solid, dashed, dotted or none (none for bars and for points not joined by a line).",
                "If something cannot be read, write UNKNOWN. Do not infer or invent missing information.",
            ]

            return {
                "expertise": expertise,
                "initialization": initialization,
                "definitions": {},
                "objective": objective,
                "answer_schema": {
                    "Format": schema,
                    "Rules": "\n".join(f"- {r}" for r in rules),
                },
                "conclusion": (
                    "Return ONLY the requested structure. "
                    "Do not include explanations, markdown, headers, or comments."
                ),
            }


class PromptCreationSeriesDataPrompt(BaseModel):

    def build_series_prompt_json(
        self,
        x_axis: str,
        x_ticks: List[str],
        y_axis: str,
        y_ticks: List[str],
        series_name: str,
        series_color: str,
        series_marker: str,
        series_line: str
    ) -> dict:
        expertise = (
            "You are an expert in precisely locating data points on scientific graphs "
            "using axis tick marks and grid lines as geometric reference points."
        )

        initialization = (
            "Carefully inspect the entire graph before extracting any values. "
            "Pay particular attention to the axes, their tick marks, and the grid lines added to guide precise point localization. "
            "Use these visual references to estimate the coordinates as accurately as possible."
        )

        objective = (
            f'Extract all visible data points belonging ONLY to the series "{series_name}". '
            f'This series is visually identified in the legend by: '
            f'color={series_color}, marker={series_marker}, line style={series_line}. '
            f'Use these visual characteristics to identify and follow ONLY this series. '
            f'The x-axis is "{x_axis}" with visible ticks {x_ticks}. '
            f'The y-axis is "{y_axis}" with visible ticks {y_ticks}.'
        )

        schema = """SERIES: <series name>
        POINTS:
        - (x1, y1)
        - (x2, y2)
        - (x3, y3)"""

        rules = [
            f'1. Start by identifying and following ONLY the "{series_name}" serie.',
            "2. Read the data points from left to right along the x-axis.",
            "3. Determine each x-value by locating the point relative to the visible x-axis tick marks and the added vertical grid lines.",
            "4. Determine each y-value by locating the point relative to the visible y-axis tick marks and the added horizontal grid lines.",
            "5. Use the grid lines as precise geometric guides when determining the position of each point.",
            f'6. Do not infer, invent, or add points that are not visibly present for "{series_name}" serie.',
            "7. If a coordinate cannot be determined with sufficient confidence, use N/A for that coordinate.",
            "8. Each extracted point must contain exactly one x-value and one corresponding y-value.",
            "9. Preserve the actual number of visible data points; do not create additional points based on the line connecting them.",
            "10. Return points ONLY in the format shown: one '(x, y)' pair per line, prefixed with '-'.",
            f'11. At the end double check the number of points in the list and the number of markers for "{series_name}" serie, it should be the same.'
        ]

        return {
            "expertise": expertise,
            "initialization": initialization,
            "definitions": {
                "data_point": (
                    "A visible point belonging to the requested series, "
                    "represented by its x-coordinate and corresponding y-coordinate."
                ),
                "unknown": (
                    "Use N/A when a coordinate cannot be determined confidently "
                    "from the graph and its tick/grid references."
                ),
            },
            "objective": objective,
            "answer_schema": {
                "Format": schema,
                "Rules": "\n".join(f"- {r}" for r in rules),
            },
            "conclusion": (
                "Return ONLY the requested structure. "
                "Do not include reasoning, explanations, markdown, or any extra text "
            ),
        }


def make_tick_windows(n_ticks: int, ticks_per_window: int = 3, overlap_ticks: int = 1):
    """
    Split n_ticks tick indices into overlapping windows.
    Returns a list of (start_idx, end_idx) inclusive tick-index ranges.
    Same windowing logic as the image-crop version, but here it's used to
    slice the TEXT tick list only -- the image itself is never cropped.
    """
    if overlap_ticks >= ticks_per_window:
        raise ValueError("overlap_ticks must be smaller than ticks_per_window.")
    if ticks_per_window < 2:
        raise ValueError("ticks_per_window must be >= 2 (a window needs two tick anchors).")

    windows = []
    start = 0
    while start < n_ticks - 1:
        end = min(start + ticks_per_window - 1, n_ticks - 1)
        windows.append((start, end))
        if end == n_ticks - 1:
            break
        start = end - overlap_ticks
    return windows





class PromptCreationVerifySeriesPrompt(BaseModel):

    def build_verify_prompt_json(
        self,
        series_name: str,
        series_color: str,
        series_marker: str,
        series_line: str,
        extracted_points: List[Any],
    ) -> dict:
        expertise = (
            "You are a scientific graph data verifier. "
            "The image is the source of truth."
        )

        objective = (
            f'Verify series "{series_name}" '
            f'(color={series_color}, marker={series_marker}, line={series_line}). '
            f"Previous extraction: {extracted_points}. "
            "Independently inspect the image and return the complete corrected point list."
        )

        schema = """POINT_COUNT_CHECK: <matches / does not match — brief note>

        POINTS:
        - (x, y)
        - (x, y)"""

        rules = [
            "Count the series markers directly from the image.",
            "Verify every previous point against its marker and the axis ticks.",
            "Correct inaccurate coordinates.",
            "Add visible missing markers.",
            "Remove points that do not belong to this series.",
            "Do not infer points that are not visibly supported by the graph.",
            "Use N/A when a coordinate cannot be read reliably.",
            "Return only the requested schema; no reasoning or extra text.",
        ]

        return {
            "expertise": expertise,
            "initialization": "",
            "definitions": {},
            "objective": objective,
            "answer_schema": {
                "Format": schema,
                "Rules": "\n".join(f"- {r}" for r in rules),
            },
            "conclusion": (
                "Return ONLY the requested structure. "
                "Do not include explanations, markdown, headers, or extra comments."
            ),
        }