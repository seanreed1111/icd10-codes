# ICD-10-CM Lookup Benchmark

**Run date:** 2026-12-30 14:41:58  
**Code set:** FY2027 (October 1, 2026)  
**KB size:** 74,880  
**Retriever:** TfidfRetriever (word 1-2 grams, English stop words)  
**Searched top:** 10 (MRR counts a code outside the top 10 as 0)

## By source

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| All | 567 | 0.307 | 0.503 | 0.391 |
| index | 300 | 0.307 | 0.507 | 0.391 |
| lay | 247 | 0.251 | 0.457 | 0.342 |
| test_v1 | 20 | 1.000 | 1.000 | 1.000 |

## By the kind of code expected

Lay phrases rarely give detail, so many expect a code whose description says "unspecified".

| Cases | n | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| Expects an "unspecified" code | 196 | 0.204 | 0.469 | 0.321 |
| Expects a specific code | 371 | 0.361 | 0.520 | 0.428 |

## Misses

Up to 15 cases per source whose code was not ranked first.

### index (208 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| Abnormal, abnormality, abnormalities, scan, thyroid | R946 | 2 | R9402 Abnormal brain scan |
| Abscess, phagedenic NOS | L0291 | >10 | O4403 Complete placenta previa NOS or without hemorrhage, third trimester |
| Abscess, rupture | L0291 | >10 | K651 Peritoneal abscess |
| Abscess, sub-fascial, following an obstetrical procedure | O8602 | >10 | O8604 Sepsis following an obstetrical procedure |
| Absence, artery, coronary | Q245 | >10 | I25729 Atherosclerosis of autologous artery coronary artery bypass graft(s) with unspecified angina pectoris |
| Absence, osseous meatus | Q164 | >10 | Q6475 Double urinary meatus |
| Acid, phosphatase deficiency | E8339 | >10 | E54 Ascorbic acid deficiency |
| Adenocarcinoma, follicular, moderately differentiated | C73 | >10 | C7A1 Malignant poorly differentiated neuroendocrine tumors |
| Adenocarcinoma, islet cell, with exocrine, mixed, unspecified site | C259 | >10 | F3160 Bipolar disorder, current episode mixed, unspecified |
| Aftercare, following surgery, attention to, sutures | Z4802 | >10 | Z483 Aftercare following surgery for neoplasm |
| Alcohol, alcoholic, alcohol-induced, deterioration | F1097 | >10 | F10188 Alcohol abuse with other alcohol-induced disorder |
| Anemia, diphasic | D531 | >10 | D649 Anemia, unspecified |
| Anemia, sideropenic, due to blood loss, acute | D62 | >10 | P613 Congenital anemia from fetal blood loss |
| Anomaly, anomalous, penis | Q5569 | >10 | Q340 Anomaly of pleura |
| Apnea, apneic, sleep | G4730 | 2 | G4739 Other sleep apnea |

### lay (185 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
| high blood pressure | I10 | >10 | Z0131 Encounter for examination of blood pressure with abnormal findings |
| high cholesterol | E7800 | >10 | E7879 Other disorders of bile acid and cholesterol metabolism |
| asthma | J45909 | 3 | J45998 Other asthma |
| asthma attack | J45901 | 5 | J45998 Other asthma |
| copd | J449 | >10 | (nothing) |
| emphysema | J439 | 2 | J438 Other emphysema |
| pneumonia | J189 | >10 | J1289 Other viral pneumonia |
| the flu | J111 | >10 | (nothing) |
| sore throat | J029 | >10 | R041 Hemorrhage from throat |
| strep throat | J020 | >10 | R041 Hemorrhage from throat |
| sinus infection | J329 | >10 | J338 Other polyp of sinus |
| acute sinusitis | J0190 | 2 | J0180 Other acute sinusitis |
| ear infection | H6690 | >10 | H61329 Acquired stenosis of external ear canal secondary to inflammation and infection, unspecified ear |
| pink eye | H1030 | >10 | H5440 Blindness, one eye, unspecified eye |
| stye on eyelid | H00019 | >10 | H02535 Eyelid retraction left lower eyelid |

### test_v1 (0 not ranked first)

| Phrase | Expected | Rank | Top result |
|---|---|---|---|
