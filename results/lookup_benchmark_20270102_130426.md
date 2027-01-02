# ICD-10-CM Lookup Benchmark

**Run date:** 2027-01-02 13:04:26  
**Code set:** FY2027 (October 1, 2026)  
**KB size:** 74,880  
**Retriever:** BM25 (bm25s, Lucene, k1=1.5, b=0.75; keeps with/without/not/no)  
**Searched top:** 10 (MRR counts a code outside the top 10 as 0)  
**Index load:** 3.7 s  
**Search time:** 4.7 ms per query

## By source

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| All | 762 | 0.770 | 0.870 | 0.812 |
| index | 300 | 0.530 | 0.760 | 0.624 |
| lay | 247 | 0.943 | 0.960 | 0.951 |
| test_v1 | 20 | 1.000 | 1.000 | 1.000 |
| typo | 195 | 0.897 | 0.913 | 0.906 |

## No good match

How many first results `icd10-search` shows, and how many it replaces with "no good match".

| Cases | Right, shown | Right, hidden | Wrong, shown | Wrong, hidden |
|---|---|---|---|---|
| All | 578 | 9 | 135 | 30 |
| index | 154 | 5 | 120 | 16 |
| lay | 231 | 2 | 9 | 5 |
| test_v1 | 20 | 0 | 0 | 0 |
| typo | 173 | 2 | 6 | 9 |

## By the kind of code expected

Lay phrases rarely give detail, so many expect a code whose description says "unspecified".

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| Expects an "unspecified" code | 323 | 0.861 | 0.923 | 0.885 |
| Expects a specific code | 439 | 0.704 | 0.831 | 0.759 |

## Misses

Up to 15 cases per source whose code was not ranked first.

### index (141 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| Abnormal, abnormality, abnormalities, scan, thyroid | R946 | 4 | R9402 Abnormal brain scan |
| Abscess, phagedenic NOS | L0291 | 6 | A57 Chancroid |
| Abscess, rupture | L0291 | 3 | N7091 Salpingitis, unspecified |
| Absence, artery, coronary | Q245 | 6 | Q278 Other specified congenital malformations of peripheral vascular system |
| Absence, osseous meatus | Q164 | >10 | Q161 Congenital absence, atresia and stricture of auditory canal (external) |
| Aftercare, following surgery, attention to, sutures | Z4802 | 4 | Z4803 Encounter for change or removal of drains |
| Alcohol, alcoholic, alcohol-induced, deterioration | F1097 | 3 | F1027 Alcohol dependence with alcohol-induced persisting dementia |
| Anemia, diphasic | D531 | >10 | A841 Central European tick-borne encephalitis |
| Anemia, sideropenic, due to blood loss, acute | D62 | 3 | D500 Iron deficiency anemia secondary to blood loss (chronic) |
| Anomaly, anomalous, penis | Q5569 | 6 | Q899 Congenital malformation, unspecified |
| Arteriosclerosis, arteriosclerotic, extremities, bypass graft, nonautologous biological graft, leg, left | I70502 | >10 | I70509 Unspecified atherosclerosis of nonautologous biological bypass graft(s) of the extremities, unspecified extremity |
| Arteriosclerosis, arteriosclerotic, extremities, bypass graft, nonautologous biological graft, leg, right, with, rest pain | I70521 | >10 | I70522 Atherosclerosis of nonautologous biological bypass graft(s) of the extremities with rest pain, left leg |
| Arteriosclerosis, arteriosclerotic, with, critical limb ischemia, bypass graft, nonbiological graft, leg, right, with, rest pain | I70621 | 4 | I70622 Atherosclerosis of nonbiological bypass graft(s) of the extremities with rest pain, left leg |
| Arteriosclerosis, arteriosclerotic, with, critical limb ischemia, leg, with, rest pain | I70229 | 5 | I70221 Atherosclerosis of native arteries of extremities with rest pain, right leg |
| Arthritis, arthritic, pneumococcal | M0010 | >10 | M0018 Pneumococcal arthritis, vertebrae |

### lay (14 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| asthma attack | J45901 | >10 | J45998 Other asthma |
| missed period | N912 | >10 | O021 Missed abortion |
| trouble sleeping | G479 | >10 | G4700 Insomnia, unspecified |
| anorexia | F5000 | 2 | R630 Anorexia |
| pinched nerve in neck | M5412 | >10 | S149XXA Injury of unspecified nerves of neck, initial encounter |
| herniated disc lower back | M5126 | 3 | M5124 Other intervertebral disc displacement, thoracic region |
| concussion | S060X0A | >10 | S060X9A Concussion with loss of consciousness of unspecified duration, initial encounter |
| itchy skin | L299 | >10 | B749 Filariasis, unspecified |
| coughing up blood | R042 | >10 | Z52090 Other blood donor, whole blood |
| bee sting allergy | Z91030 | 7 | T63441A Toxic effect of venom of bees, accidental (unintentional), initial encounter |
| routine prenatal checkup | Z3490 | 2 | K006 Disturbances in tooth eruption |
| fibroids | D259 | 3 | D219 Benign neoplasm of connective and other soft tissue, unspecified |
| leaking urine | R32 | >10 | Z62892 Runaway [from current living environment] |
| bedwetting | N3944 | >10 | R32 Unspecified urinary incontinence |

### test_v1 (0 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|

### typo (20 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| ashtma attack | J45901 | >10 | J45998 Other asthma |
| trouble slepeing | G479 | >10 | G4700 Insomnia, unspecified |
| anoerxia | F5000 | 2 | R630 Anorexia |
| picnhed nerve in neck | M5412 | >10 | S149XXA Injury of unspecified nerves of neck, initial encounter |
| herinated disc lower back | M5126 | >10 | M9956 Intervertebral disc stenosis of neural canal of lower extremity |
| concsusion | S060X0A | >10 | S060X9A Concussion with loss of consciousness of unspecified duration, initial encounter |
| toneail fungus | B351 | 9 | B369 Superficial mycosis, unspecified |
| couhging up blood | R042 | >10 | Z52090 Other blood donor, whole blood |
| allregies | T7840XA | >10 | (nothing) |
| bee sting alelrgy | Z91030 | 7 | T63441A Toxic effect of venom of bees, accidental (unintentional), initial encounter |
| nearisghted | H5210 | >10 | (nothing) |
| farsgihted | H5200 | >10 | (nothing) |
| blrury vision | H538 | >10 | H532 Diplopia |
| rigning in the ears | H9319 | >10 | Q174 Misplaced ear |
| earwax bulidup | H6120 | 2 | H6123 Impacted cerumen, bilateral |
