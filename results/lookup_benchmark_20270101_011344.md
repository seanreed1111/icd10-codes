# ICD-10-CM Lookup Benchmark

**Run date:** 2027-01-01 01:13:44  
**Code set:** FY2027 (October 1, 2026)  
**KB size:** 74,880  
**Retriever:** TF-IDF (word 1-2 grams, English stop words), cosine  
**Searched top:** 10 (MRR counts a code outside the top 10 as 0)  
**Index load:** 0.7 s  
**Search time:** 41.2 ms per query

## By source

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| All | 762 | 0.411 | 0.692 | 0.529 |
| index | 300 | 0.270 | 0.623 | 0.412 |
| lay | 247 | 0.478 | 0.729 | 0.589 |
| test_v1 | 20 | 1.000 | 1.000 | 1.000 |
| typo | 195 | 0.482 | 0.718 | 0.587 |

## By the kind of code expected

Lay phrases rarely give detail, so many expect a code whose description says "unspecified".

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| Expects an "unspecified" code | 317 | 0.388 | 0.697 | 0.523 |
| Expects a specific code | 445 | 0.427 | 0.688 | 0.534 |

## Misses

Up to 15 cases per source whose code was not ranked first.

### index (219 not ranked first)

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

### lay (129 not ranked first)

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

### typo (101 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| type 1 diaebtes | E109 | 2 | E1010 Type 1 diabetes mellitus with ketoacidosis without coma |
| ashtma | J45909 | 2 | J45998 Other asthma |
| ashtma attack | J45901 | >10 | J45998 Other asthma |
| empyhsema | J439 | 2 | J438 Other emphysema |
| sore thorat | J029 | >10 | L8996 Pressure-induced deep tissue damage of unspecified site |
| strep thorat | J020 | >10 | S229XXS Fracture of bony thorax, part unspecified, sequela |
| acute sinsuitis | J0190 | 2 | J0180 Other acute sinusitis |
| ear infcetion | H6690 | >10 | S0991XS Unspecified injury of ear, sequela |
| stye on eyleid | H00019 | 7 | H00015 Hordeolum externum left lower eyelid |
| stmoach ulcer | K259 | 9 | K250 Acute gastric ulcer with hemorrhage |
| galltsones | K8020 | >10 | O99619 Diseases of the digestive system complicating pregnancy, unspecified trimester |
| appenidcitis | K3580 | 3 | K36 Other appendicitis |
| constpiation | K5900 | 2 | K5909 Other constipation |
| irrtiable bowel syndrome | K589 | 2 | K588 Other irritable bowel syndrome |
| stmoach flu | A084 | 2 | J09X2 Influenza due to identified novel influenza A virus with other respiratory manifestations |
