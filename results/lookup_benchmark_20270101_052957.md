# ICD-10-CM Lookup Benchmark

**Run date:** 2027-01-01 05:29:57  
**Code set:** FY2027 (October 1, 2026)  
**KB size:** 74,880  
**Retriever:** BM25 (bm25s, Lucene, k1=1.5, b=0.75; keeps with/without/not/no)  
**Searched top:** 10 (MRR counts a code outside the top 10 as 0)  
**Index load:** 1.5 s  
**Search time:** 3.2 ms per query

## By source

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| All | 762 | 0.627 | 0.782 | 0.692 |
| index | 300 | 0.493 | 0.750 | 0.598 |
| lay | 247 | 0.696 | 0.794 | 0.738 |
| test_v1 | 20 | 1.000 | 1.000 | 1.000 |
| typo | 195 | 0.708 | 0.795 | 0.747 |

## By the kind of code expected

Lay phrases rarely give detail, so many expect a code whose description says "unspecified".

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| Expects an "unspecified" code | 323 | 0.650 | 0.786 | 0.704 |
| Expects a specific code | 439 | 0.610 | 0.779 | 0.683 |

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

### lay (75 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| asthma attack | J45901 | >10 | J45998 Other asthma |
| copd | J449 | >10 | J441 Chronic obstructive pulmonary disease with (acute) exacerbation |
| the flu | J111 | 3 | J09X2 Influenza due to identified novel influenza A virus with other respiratory manifestations |
| sore throat | J029 | 3 | A360 Pharyngeal diphtheria |
| strep throat | J020 | >10 | R041 Hemorrhage from throat |
| sinus infection | J329 | 3 | J324 Chronic pansinusitis |
| ear infection | H6690 | >10 | H61329 Acquired stenosis of external ear canal secondary to inflammation and infection, unspecified ear |
| gallstones | K8020 | >10 | O99611 Diseases of the digestive system complicating pregnancy, first trimester |
| stomach flu | A084 | 2 | J09X2 Influenza due to identified novel influenza A virus with other respiratory manifestations |
| food poisoning | A059 | 3 | A051 Botulism food poisoning |
| urinary tract infection | N390 | 10 | P393 Neonatal urinary tract infection |
| enlarged prostate | N400 | 3 | N402 Nodular prostate without lower urinary tract symptoms |
| vaginal yeast infection | B3731 | 6 | B379 Candidiasis, unspecified |
| painful periods | N946 | 7 | N926 Irregular menstruation, unspecified |
| menopause symptoms | N951 | 5 | E28319 Asymptomatic premature menopause |

### test_v1 (0 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|

### typo (57 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| ashtma attack | J45901 | >10 | J45998 Other asthma |
| sore thorat | J029 | 3 | A360 Pharyngeal diphtheria |
| strep thorat | J020 | >10 | R041 Hemorrhage from throat |
| sinus infcetion | J329 | 3 | J324 Chronic pansinusitis |
| ear infcetion | H6690 | >10 | H61329 Acquired stenosis of external ear canal secondary to inflammation and infection, unspecified ear |
| galltsones | K8020 | >10 | O99611 Diseases of the digestive system complicating pregnancy, first trimester |
| stmoach flu | A084 | 2 | J09X2 Influenza due to identified novel influenza A virus with other respiratory manifestations |
| food poiosning | A059 | 3 | A051 Botulism food poisoning |
| urinary tract infcetion | N390 | 10 | P393 Neonatal urinary tract infection |
| enlraged prostate | N400 | 3 | N402 Nodular prostate without lower urinary tract symptoms |
| vaginal yeast infcetion | B3731 | 6 | B379 Candidiasis, unspecified |
| paniful periods | N946 | 7 | N926 Irregular menstruation, unspecified |
| menpoause symptoms | N951 | 5 | E28319 Asymptomatic premature menopause |
| morning sicnkess | O210 | >10 | T753XXS Motion sickness, sequela |
| mini storke | G459 | >10 | I639 Cerebral infarction, unspecified |
