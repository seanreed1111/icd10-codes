# ICD-10-CM Lookup Benchmark

**Run date:** 2026-12-30 19:59:16  
**Code set:** FY2027 (October 1, 2026)  
**KB size:** 74,880  
**Retriever:** TfidfRetriever (word 1-2 grams, English stop words)  
**Searched top:** 10 (MRR counts a code outside the top 10 as 0)

## By source

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| All | 567 | 0.383 | 0.677 | 0.505 |
| index | 300 | 0.267 | 0.620 | 0.408 |
| lay | 247 | 0.474 | 0.721 | 0.583 |
| test_v1 | 20 | 1.000 | 1.000 | 1.000 |

## By the kind of code expected

Lay phrases rarely give detail, so many expect a code whose description says "unspecified".

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| Expects an "unspecified" code | 196 | 0.362 | 0.679 | 0.498 |
| Expects a specific code | 371 | 0.394 | 0.677 | 0.509 |

## Misses

Up to 15 cases per source whose code was not ranked first.

### index (220 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| Abnormal, abnormality, abnormalities, scan, thyroid | R946 | >10 | R944 Abnormal results of kidney function studies |
| Abscess, phagedenic NOS | L0291 | 3 | A57 Chancroid |
| Absence, artery, coronary | Q245 | 6 | Q278 Other specified congenital malformations of peripheral vascular system |
| Absence, osseous meatus | Q164 | >10 | Q161 Congenital absence, atresia and stricture of auditory canal (external) |
| Activation, mast cell, monoclonal | D8941 | 5 | D8940 Mast cell activation, unspecified |
| Aftercare, following surgery, attention to, sutures | Z4802 | 3 | Z4800 Encounter for change or removal of nonsurgical wound dressing |
| Alcohol, alcoholic, alcohol-induced, deterioration | F1097 | 3 | F1027 Alcohol dependence with alcohol-induced persisting dementia |
| Alkalosis, metabolic | E873 | 3 | P7441 Alkalosis of newborn |
| Anemia, diphasic | D531 | >10 | A841 Central European tick-borne encephalitis |
| Anemia, sideropenic, due to blood loss, acute | D62 | 3 | D500 Iron deficiency anemia secondary to blood loss (chronic) |
| Anomaly, anomalous, penis | Q5569 | >10 | Q899 Congenital malformation, unspecified |
| Apnea, apneic, sleep | G4730 | >10 | G4731 Primary central sleep apnea |
| Arteriosclerosis, arteriosclerotic, extremities, bypass graft, nonautologous biological graft, leg, left | I70502 | >10 | I70509 Unspecified atherosclerosis of nonautologous biological bypass graft(s) of the extremities, unspecified extremity |
| Arteriosclerosis, arteriosclerotic, extremities, bypass graft, nonautologous biological graft, leg, right, with, rest pain | I70521 | 9 | I70501 Unspecified atherosclerosis of nonautologous biological bypass graft(s) of the extremities, right leg |
| Arteriosclerosis, arteriosclerotic, with, critical limb ischemia, bypass graft, nonbiological graft, leg, right, with, rest pain | I70621 | 2 | I70321 Atherosclerosis of unspecified type of bypass graft(s) of the extremities with rest pain, right leg |

### lay (130 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| type 1 diabetes | E109 | 2 | E1010 Type 1 diabetes mellitus with ketoacidosis without coma |
| asthma | J45909 | 2 | J45998 Other asthma |
| asthma attack | J45901 | >10 | J45998 Other asthma |
| copd | J449 | >10 | J441 Chronic obstructive pulmonary disease with (acute) exacerbation |
| emphysema | J439 | 2 | J438 Other emphysema |
| the flu | J111 | 3 | J09X2 Influenza due to identified novel influenza A virus with other respiratory manifestations |
| strep throat | J020 | >10 | S199XXS Unspecified injury of neck, sequela |
| acute sinusitis | J0190 | 2 | J0180 Other acute sinusitis |
| ear infection | H6690 | >10 | S0991XS Unspecified injury of ear, sequela |
| pink eye | H1030 | >10 | H10029 Other mucopurulent conjunctivitis, unspecified eye |
| stye on eyelid | H00019 | 7 | H00015 Hordeolum externum left lower eyelid |
| stomach ulcer | K259 | 9 | K250 Acute gastric ulcer with hemorrhage |
| gallstones | K8020 | >10 | O99619 Diseases of the digestive system complicating pregnancy, unspecified trimester |
| appendicitis | K3580 | 3 | K36 Other appendicitis |
| constipation | K5900 | 2 | K5909 Other constipation |

### test_v1 (0 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
