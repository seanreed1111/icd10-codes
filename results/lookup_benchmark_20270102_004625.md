# ICD-10-CM Lookup Benchmark

**Run date:** 2027-01-02 00:46:25  
**Code set:** FY2027 (October 1, 2026)  
**KB size:** 74,880  
**Retriever:** BM25 (bm25s, Lucene, k1=1.5, b=0.75; keeps with/without/not/no)  
**Searched top:** 10 (MRR counts a code outside the top 10 as 0)  
**Index load:** 1.6 s  
**Search time:** 3.2 ms per query

## By source

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| All | 762 | 0.664 | 0.814 | 0.727 |
| index | 300 | 0.493 | 0.750 | 0.598 |
| lay | 247 | 0.765 | 0.854 | 0.804 |
| test_v1 | 20 | 1.000 | 1.000 | 1.000 |
| typo | 195 | 0.764 | 0.841 | 0.798 |

## By the kind of code expected

Lay phrases rarely give detail, so many expect a code whose description says "unspecified".

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| Expects an "unspecified" code | 323 | 0.706 | 0.836 | 0.757 |
| Expects a specific code | 439 | 0.633 | 0.797 | 0.704 |

## Misses

Up to 15 cases per source whose code was not ranked first.

### index (152 not ranked first)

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
| Anomaly, anomalous, penis | Q5569 | 3 | Q899 Congenital malformation, unspecified |
| Apnea, apneic, sleep | G4730 | >10 | G4731 Primary central sleep apnea |
| Arteriosclerosis, arteriosclerotic, extremities, bypass graft, nonautologous biological graft, leg, left | I70502 | >10 | I70509 Unspecified atherosclerosis of nonautologous biological bypass graft(s) of the extremities, unspecified extremity |
| Arteriosclerosis, arteriosclerotic, extremities, bypass graft, nonautologous biological graft, leg, right, with, rest pain | I70521 | >10 | I70522 Atherosclerosis of nonautologous biological bypass graft(s) of the extremities with rest pain, left leg |
| Arteriosclerosis, arteriosclerotic, with, critical limb ischemia, bypass graft, nonbiological graft, leg, right, with, rest pain | I70621 | 4 | I70622 Atherosclerosis of nonbiological bypass graft(s) of the extremities with rest pain, left leg |
| Arteriosclerosis, arteriosclerotic, with, critical limb ischemia, leg, with, rest pain | I70229 | 5 | I70221 Atherosclerosis of native arteries of extremities with rest pain, right leg |

### lay (58 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| asthma attack | J45901 | >10 | J45998 Other asthma |
| ear infection | H6690 | 2 | H6693 Otitis media, unspecified, bilateral |
| food poisoning | A059 | 3 | A051 Botulism food poisoning |
| urinary tract infection | N390 | 10 | P393 Neonatal urinary tract infection |
| vaginal yeast infection | B3731 | 7 | B379 Candidiasis, unspecified |
| menopause symptoms | N951 | 5 | E28319 Asymptomatic premature menopause |
| missed period | N912 | >10 | O021 Missed abortion |
| morning sickness | O210 | >10 | T753XXS Motion sickness, sequela |
| trouble sleeping | G479 | >10 | G4700 Insomnia, unspecified |
| anorexia | F5000 | 2 | R630 Anorexia |
| lower back pain | M5450 | >10 | R1030 Lower abdominal pain, unspecified |
| pinched nerve in neck | M5412 | >10 | S149XXS Injury of unspecified nerves of neck, sequela |
| herniated disc lower back | M5126 | 3 | M5124 Other intervertebral disc displacement, thoracic region |
| flat feet | M2140 | 6 | Q6650 Congenital pes planus, unspecified foot |
| ankle sprain | S93409A | 4 | S93409S Sprain of unspecified ligament of unspecified ankle, sequela |

### test_v1 (0 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|

### typo (46 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| ashtma attack | J45901 | >10 | J45998 Other asthma |
| ear infcetion | H6690 | 2 | H6693 Otitis media, unspecified, bilateral |
| food poiosning | A059 | 3 | A051 Botulism food poisoning |
| urinary tract infcetion | N390 | 10 | P393 Neonatal urinary tract infection |
| vaginal yeast infcetion | B3731 | 7 | B379 Candidiasis, unspecified |
| menpoause symptoms | N951 | 5 | E28319 Asymptomatic premature menopause |
| morning sicnkess | O210 | >10 | T753XXS Motion sickness, sequela |
| trouble slepeing | G479 | >10 | G4700 Insomnia, unspecified |
| anoerxia | F5000 | 2 | R630 Anorexia |
| picnhed nerve in neck | M5412 | >10 | S149XXS Injury of unspecified nerves of neck, sequela |
| herinated disc lower back | M5126 | >10 | M9956 Intervertebral disc stenosis of neural canal of lower extremity |
| ankle sparin | S93409A | 4 | S93409S Sprain of unspecified ligament of unspecified ankle, sequela |
| brkoen wrist | S62109A | 4 | S62109S Fracture of unspecified carpal bone, unspecified wrist, sequela |
| brkoen ankle | S82899A | >10 | M84473S Pathological fracture, unspecified ankle, sequela |
| brkoen hip | S72009A | >10 | M84359S Stress fracture, hip, unspecified, sequela |
