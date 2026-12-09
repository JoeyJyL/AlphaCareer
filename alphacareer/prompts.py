"""The five Appendix prompts of the paper, verbatim, and the fixed vocabularies they refer to.

Appendix A.1-A.2: EMPLOYER_PROMPT and SEEKER_PROMPT, the agents f_m of Eq. 1 (Sec. 4.2). Appendix A.4-A.6:
EXTRACT_PROMPT (Learning, Sec. 5.2), CONSOLIDATE_PROMPT and VERIFY_PROMPT (Refinement, Sec. 5.3), with the
side-dependent words of the table in Appendix A.4 (SIDE_WORDS). VOCABULARY is the applicability vocabulary
of the extraction prompt, which the consolidation prompt repeats.
`fill` substitutes {name} placeholders in one pass, so the JSON braces of the templates stay literal.
"""
import re

LETTER = {"employer": "E", "seeker": "S"}  # paper m in {E, S}; first letter of insight ids
AXES = {  # the evaluation dimensions D_m of the rationale layer; order = weight index = axis index
    "employer": ["Industry & Organizational Affiliation Fit", "Skill & Requirement Coverage",
                 "Role-Trajectory Fit", "Seniority Fit", "Compensation Fit", "Education & Field Relevance"],
    "seeker": ["Career Growth & Progression", "Compensation Expectation", "Industry Outlook & Risk",
               "Team / Company Culture Fit", "Commute & Relocation", "Competition-Aware Self-Assessment"],
}
NAICS2_LABELS = {  # public NAICS 2017 sector names
    "11": "Agriculture, Forestry, Fishing and Hunting", "21": "Mining, Quarrying, and Oil and Gas Extraction",
    "22": "Utilities", "23": "Construction", "31": "Manufacturing", "32": "Manufacturing", "33": "Manufacturing",
    "42": "Wholesale Trade", "44": "Retail Trade", "45": "Retail Trade", "48": "Transportation and Warehousing",
    "49": "Transportation and Warehousing", "51": "Information", "52": "Finance and Insurance",
    "53": "Real Estate and Rental and Leasing", "54": "Professional, Scientific, and Technical Services",
    "55": "Management of Companies and Enterprises",
    "56": "Administrative and Support and Waste Management and Remediation Services",
    "61": "Educational Services", "62": "Health Care and Social Assistance",
    "71": "Arts, Entertainment, and Recreation", "72": "Accommodation and Food Services",
    "81": "Other Services (except Public Administration)", "92": "Public Administration",
}
SOC_MAJOR = {  # role families = SOC 2018 major groups
    "11": "Management", "13": "Business and Financial Operations", "15": "Computer and Mathematical",
    "17": "Architecture and Engineering", "19": "Life, Physical, and Social Science",
    "21": "Community and Social Service", "23": "Legal", "25": "Educational Instruction and Library",
    "27": "Arts, Design, Entertainment, Sports, and Media", "29": "Healthcare Practitioners and Technical",
    "31": "Healthcare Support", "33": "Protective Service", "35": "Food Preparation and Serving Related",
    "37": "Building and Grounds Cleaning and Maintenance", "39": "Personal Care and Service",
    "41": "Sales and Related", "43": "Office and Administrative Support", "45": "Farming, Fishing, and Forestry",
    "47": "Construction and Extraction", "49": "Installation, Maintenance, and Repair", "51": "Production",
    "53": "Transportation and Material Moving", "55": "Military Specific",
}
DEGREES = ("high school", "associate", "bachelor", "master", "mba", "doctor")
SCALES = {"Startup(<50)": "S", "Small(50-200)": "S", "Medium(200-1k)": "M", "Large(1k-10k)": "L",
          "Enterprise(>10k)": "XL"}  # company-size classes -> the paper's codes
INTENSITIES = ("low", "moderate", "high", "extreme")

SIDE_WORDS = {  # Appendix A.4 table of side-dependent placeholder values (company side = employer)
    "employer": {"fixed_key": "the_job_posting", "fixed_label": "job posting being filled",
                 "items": "candidates", "item": "candidate", "outcome": "the candidate actually hired",
                 "req_prefix": "jd_*", "eff_prefix": "seeker_*", "max_ops": "3"},
    "seeker": {"fixed_key": "the_seeker", "fixed_label": "seeker's profile",
               "items": "postings", "item": "posting", "outcome": "the posting the seeker actually took",
               "req_prefix": "seeker_*", "eff_prefix": "jd_*", "max_ops": "3"},
}
EXAMPLE_APP = {"employer": {"jd_seniority_max": 2, "seeker_n_jobs_min": 4},
               "seeker": {"seeker_seniority_max": 3, "jd_salary_min": 60000}}

_PLACEHOLDER = re.compile(r"\{([a-z0-9_]+)\}")


def fill(template, **values):
    """Replace every {name} of `template` by str(values[name]) in one pass (inserted text is not re-scanned)."""
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def naics_label(code):
    return NAICS2_LABELS.get(code, "unlabeled")


# Appendix A.1 Employer Agent
EMPLOYER_PROMPT = """You are an HR recruiter at the hiring company below. Screen the {n} applicants and rank them
by how well each FITS this role. Reward fit to the requisition, not generic prestige.

Work in THREE steps, output as ONE JSON object (in this order):

(a) scores - FIRST, score EACH applicant on 6 fit axes (integer 0-10; use the full range,
    9-10 = strong fit, 0-3 = clear misfit):
      - "Industry & Organizational Affiliation Fit": applicant's industry trajectory vs this
        role's industry (incl. plausible adjacent moves); has the applicant worked at this
        company or similar industry/scale/type orgs? Recent industry weighs most.
      - "Skill & Requirement Coverage": applicant's skills vs the role's core_skill_requirements.
      - "Role-Trajectory Fit": does the applicant's career path plausibly lead INTO this title?
      - "Seniority Fit": level match - penalize BOTH under- and over-qualification.
      - "Compensation Fit": applicant's pay vs the role's salary band (attainable, not far off).
      - "Education & Field Relevance": fit of the applicant's education - primarily relevance of the
        FIELD OF STUDY, with school prestige and degree level as a secondary factor.
    Use these FULL names as the keys in the JSON.

(b) ranked_uids - THEN, using your scores, rank ALL {n} applicants (best fit FIRST). Weigh the
    axes by what matters for THIS role - a holistic judgment, not a blind average.

(c) rationale_top5 - for the FIRST FIVE uids in ranked_uids, one <=80-char fit-evidence string each.

Job posting:
{jd}
Past hiring observation:
{peers_block}
Applicants ({n} total):
{applicants}

Output STRICT JSON only (no prose):
{
  "scores": {
    "<uid>": {"Industry & Organizational Affiliation Fit":<0-10>, "Skill & Requirement Coverage":<0-10>,
              "Role-Trajectory Fit":<0-10>, "Seniority Fit":<0-10>, "Compensation Fit":<0-10>,
              "Education & Field Relevance":<0-10>},
    ... one entry per applicant ...
  },
  "ranked_uids": [<uid_rank1>, <uid_rank2>, ..., <uid_rank{n}>],
  "rationale_top5": {
    "<uid_rank1>": "<=80 chars", "<uid_rank2>": "<=80 chars", "<uid_rank3>": "<=80 chars",
    "<uid_rank4>": "<=80 chars", "<uid_rank5>": "<=80 chars"
  }
}
ranked_uids MUST contain ALL {n} uids exactly once. scores MUST cover ALL {n} uids.
rationale_top5 MUST have 5 keys = first 5 of ranked_uids.
"""

# Appendix A.2 Seeker Agent
SEEKER_PROMPT = """You are a job seeker reviewing {n} job postings. Rank them by how well each fits YOUR
profile, goals, and what you would realistically take.

Work in THREE steps, output as ONE JSON object (in this order):

(a) scores - FIRST, score EACH posting on 6 fit axes (integer 0-10; use the full range,
    9-10 = strong fit, 0-3 = clear mismatch):
      - "Career Growth & Progression": does this role advance your trajectory (level up, broaden scope)?
      - "Compensation Expectation": is the pay a step up / aligned with your current pay and worth?
      - "Industry Outlook & Risk": is the posting's industry stable or growing and a good bet for you?
      - "Team / Company Culture Fit": do the company's culture and work style fit your background?
      - "Commute & Relocation": is the location / relocation burden acceptable given your base?
      - "Competition-Aware Self-Assessment": realistically, are YOU a competitive applicant - would
        you clear the bar given your skills and level?
    Use these FULL names as the keys in the JSON.

(b) ranked_job_keys - THEN, using your scores, rank ALL {n} postings (best fit FIRST). Weigh the
    axes by what matters most to YOU - a holistic judgment, not a blind average.

(c) rationale_top5 - for the FIRST FIVE job_keys in ranked_job_keys, one <=80-char fit-evidence string each.

Your profile:
{profile}
Peers' career trajectory observation:
{peers_block}
Job postings ({n} total - each block contains JD + company info):
{jds}

Output STRICT JSON only (no prose):
{
  "scores": {
    "<jk>": {"Career Growth & Progression":<0-10>, "Compensation Expectation":<0-10>,
             "Industry Outlook & Risk":<0-10>, "Team / Company Culture Fit":<0-10>,
             "Commute & Relocation":<0-10>, "Competition-Aware Self-Assessment":<0-10>},
    ... one entry per posting ...
  },
  "ranked_job_keys": ["<jk_rank1>", "<jk_rank2>", ..., "<jk_rank{n}>"],
  "rationale_top5": {
    "<jk_rank1>": "<=80 chars", "<jk_rank2>": "<=80 chars", "<jk_rank3>": "<=80 chars",
    "<jk_rank4>": "<=80 chars", "<jk_rank5>": "<=80 chars"
  }
}
ranked_job_keys MUST contain ALL {n} job_keys exactly once. scores MUST cover ALL {n}.
rationale_top5 MUST have 5 keys = first 5 of ranked_job_keys.
"""

# Appendix A.4 Insight Extraction (split around its applicability vocabulary)
VOCABULARY = """Positive keys:
  seeker_seniority_min / _max        int 1-7
  seeker_degree_in                   subset of ["high school", "associate", "bachelor",
                                     "master", "mba", "doctor"]
  seeker_n_jobs_min / _max           int
  seeker_skills_any                  [skill tokens]; ANY substring match
  seeker_current_salary_min / _max   int USD
  seeker_role_family_in              [role families]; matched on the most recent job
  seeker_past_naics2_any             [naics2 codes]; matched anywhere in the work history
  jd_naics2_in                       [naics2 codes]; industry already pins {naics}, add only
                                     to widen
  jd_seniority_min / _max            int 1-7
  jd_role_family_in                  [role families]
  jd_company_scale_in                subset of ["S", "M", "L", "XL"]
  jd_salary_min / _max               int USD
  jd_work_intensity_in               subset of ["low", "moderate", "high", "extreme"]
Negative keys - matching ANY listed value disqualifies, i.e. the rule is about {items} that
LACK it:
  seeker_skills_none                 [skill tokens]; substring match
  seeker_past_naics2_none            [naics2 codes]
  jd_role_family_none                [role families]
Requirements:
  - at least one {req_prefix} key and at least one {eff_prefix} key; at most four keys;
  - keys are AND-combined, so each extra key narrows the rule;"""
EXTRACT_PROMPT = """You diagnose a hiring-simulation ranker and turn its mistakes into reusable scoring rules.
You are given the COMPLETE record of ONE ranking call it got wrong, and the current rule
library for its industry. The real outcome was not ranked first, and other {items} were
placed above it. Find the axis-level errors behind this mismatch that the library does not
yet state, and state each as a rule over TYPES of {items}.

Mismatch: {mm_id}
Industry (NAICS-2): {naics} ({naics_label})

# INPUTS
The failed call:
  1. {fixed_key} - the {fixed_label}.
  2. ranked_above_the_real_hire - the top {n_above} of the {n_above_total} {items} the ranker
     placed above the real outcome, each with its six axis scores (integers 0-10, higher =
     better fit) and available ranking rationales.
  3. the_real_hire - {outcome}, ranked {gt_rank} of {pool_n}.
  4. ranked_just_below_the_real_hire - the {n_below} {items} immediately below it, of the
     {n_below_total} ranked lower. The ranker got these comparisons RIGHT; they are the
     guardrail a rule must not break.
  5. axis_score_gaps - per axis, the mean score of the {items} in (2) minus the score of the
     real outcome, sorted worst first. A large positive gap marks where the error
     concentrated; a negative gap marks an axis where the real outcome already won.
{case}

## Current NAICS-{naics} library
Do NOT restate a claim already in the library. Under an l1 already present, prefer a new l2
pattern over a variation of an existing one.
{library}

# TAXONOMY
taxonomy_l1 - one of the six below, copied VERBATIM:
{taxonomy}
taxonomy_l2 - a sub-label you invent for the pattern within that axis: lowercase
(e.g. "industry switch", "phd inflation").

# TASK
Step 1 - Read the whole call before any number. Identify what the real outcome brought to this
  {fixed_label} that the ranker failed to credit, e.g., the features of (3).
Step 2 - Read axis_score_gaps. The top entries are where the scoring broke down.
  Count how many of the {n_above} {items} in (2) share the pattern on that axis.
Step 3 - Write at most {max_ops} insights, one per distinct axis-level error the library
  does not already state. If every error is already covered, return an empty array.

# FIELDS
claim             - WHAT WENT WRONG, stated over types, in the direction the evidence shows:
                    "When <type of {item}>, the ranker over-scores <axis> on <the signal it
                    keys on>, ranking them above <the type that should win>."
mechanism         - the GENERAL RULE this case instantiates, not a restatement of the claim:
                    "<the signal> should raise <axis> only when <qualifier>; on its own it
                    indicates <what it really shows>."
applicability     - STRUCTURED filter, evaluated by code: it decides which calls the rule
                    enters and which {items} within them it moves.
condition_text    - the same condition in prose, and the place for anything the vocabulary
                    cannot express: "Applies when <general situation>; for example, when
                    <this case>."
inapplicability   - the exception, where the signal named in claim really is evidence for
                    the axis: "Does NOT apply when <that condition>."
n_support_in_call - how many of the {n_above} {items} in (2) show the pattern.
evidence_strength - "recurring" if n_support_in_call >= 2, otherwise "single".

# APPLICABILITY VOCABULARY
""" + VOCABULARY + """

# OUTPUT
A strict JSON array only, nothing before or after. Each element:
{"op": "ADD",
 "insight": {
   "industry":          "{naics}",
   "taxonomy_l1":       "<one of the six, verbatim>",
   "taxonomy_l2":       "<lowercase, <= 2 words>",
   "applicability":     {example_app},
   "condition_text":    "Applies when ...; for example, when ...",
   "inapplicability":   "Does NOT apply when ...",
   "claim":             "<what went wrong, <= 200 chars>",
   "mechanism":         "<the general rule, <= 200 chars>",
   "evidence":          ["{mm_id}"],
   "n_support_in_call": <int>,
   "evidence_strength": "recurring" | "single"
 }}

Now take a deep breath and think step by step.
"""

# Appendix A.5 Insight Consolidation
CONSOLIDATE_PROMPT = """You maintain the rule library of a hiring-simulation ranker. Below are all rules of ONE
taxonomy cell: the current library and the insights newly extracted for it. Consolidate
them so that each regularity is stated once.

Taxonomy cell: industry {naics} ({naics_label}), axis "{l1}"

# INPUTS
  1. existing_rules - the rules of the current library in this cell, ids E1, E2, ...
  2. new_insights   - the insights extracted this round for this cell, ids N1, N2, ...
  Each rule gives its id, taxonomy_l2, claim, mechanism, condition_text, inapplicability,
  and applicability.
{cell}

# TASK
Group each new insight with the rules it restates or shares a regularity with; every
group must contain at least one new insight.
Step 1 - MERGE redundant rules. Rules are redundant when they make the same claim (same
  type of {items}, same signal, same direction of error) in different words. Merge them
  into one entry, keeping the existing rule's claim if the group has one. Its
  applicability keeps only the conditions ALL members share: a key stays only if every
  member has it, with a value covering all of them (union of lists, smallest _min,
  largest _max).
Step 2 - AGGREGATE scattered rules. Rules are scattered when each states one case of a more
  general regularity with the same direction of error, e.g. the same error under
  different role families or seniority bands. Aggregate them into one entry whose claim
  states that regularity. Its applicability keeps only the conditions the regularity
  depends on; every member must still satisfy it.

# OUTPUT
A strict JSON array only, nothing before or after; an empty array if no group is found.
Each element:
{"op": "MERGE" | "AGGREGATE",
 "members": ["<id>", ...],
 "insight": {
   "industry":        "{naics}",
   "taxonomy_l1":     "{l1}",
   "taxonomy_l2":     "<MERGE: the existing rule's l2; AGGREGATE: a new name, <= 2 words>",
   "applicability":   {<keys from the vocabulary below, including {req_prefix} key and {eff_prefix} key>},
   "condition_text":  "Applies when ...; for example, when ...",
   "inapplicability": "Does NOT apply when ...",
   "claim":           "<the shared claim, <= 200 chars>",
   "mechanism":       "<the general rule, <= 200 chars>"
 }}

# APPLICABILITY VOCABULARY
{vocabulary}

Now take a deep breath and think step by step.
"""

# Appendix A.6 Insight Verification
VERIFY_PROMPT = """You check one rule of a hiring-simulation ranker against one ranking call. The real
outcome of the call is known. Judge whether the outcome supports the rule.

Rule cell: industry {naics} ({naics_label}), axis "{l1}"

# INPUTS
  1. rule - its claim, mechanism, condition_text, and inapplicability.
  2. {fixed_key} - the {fixed_label}.
  3. ranked_above_the_real_hire - the top {n_above} {items} above the real outcome.
  4. the_real_hire - {outcome}, ranked {gt_rank} of {pool_n}.
  5. ranked_just_below_the_real_hire - the {n_below} {items} immediately below it.
  Each {item} in 3-5 gives its six axis scores, its rationale if any, and in_scope:
  true if the rule applies to this {item}, false otherwise.
{case}

# TASK
Step 1 - Check the condition. Does condition_text hold for this call and its in-scope
  {items}, without falling under inapplicability? If not, the outcome is inconclusive.
Step 2 - Check the error. Does the ranker make the error stated in the claim on the
  in-scope {items}? If not, the outcome is inconclusive.
Step 3 - Check the outcome. Suppose the ranker corrected that error. If the real outcome
  would rise, it supports the rule. If it would fall, it contradicts the rule.

# OUTPUT
A strict JSON object only:
{"verdict": "supports" | "contradicts" | "inconclusive",
 "reason":  "<= 120 chars"}

Now take a deep breath and think step by step.
"""
