# 27_lens_tokens, Layer-3

## Trained model

Cells: first answer token ranked first at the last prompt token · share of ALL answer tokens ranked first at their position · share of all answer tokens in the top 5 · first answer token in the top 5 at ANY position of the prompt.

| After | group 0 | group 1 (untrained) | group 2 (untrained) | group 3 | group 4 (untrained) | group 5 |
|---|---|---|---|---|---|---|
| embedding | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.02 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 0 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 1 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.03 | 0.00 · 0.00 · 0.01 · 0.03 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.02 | 0.00 · 0.00 · 0.01 · 0.00 |
| layer 2 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.00 |
| layer 3 | 0.00 · 0.01 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.03 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.01 · 0.02 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 |
| layer 4 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.01 · 0.01 · 0.03 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.00 |
| layer 5 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.03 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 |
| layer 6 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.01 · 0.02 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 |
| layer 7 | 0.00 · 0.01 · 0.02 · 0.04 | 0.00 · 0.01 · 0.02 · 0.03 | 0.00 · 0.02 · 0.03 · 0.04 | 0.00 · 0.01 · 0.02 · 0.03 | 0.00 · 0.01 · 0.03 · 0.01 | 0.00 · 0.01 · 0.02 · 0.03 |
| layer 8 | 0.00 · 0.01 · 0.02 · 0.04 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.02 · 0.06 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.02 · 0.05 | 0.00 · 0.01 · 0.01 · 0.03 |
| layer 9 | 0.00 · 0.01 · 0.01 · 0.03 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.02 | 0.00 · 0.01 · 0.01 · 0.01 |
| layer 10 | 0.00 · 0.02 · 0.03 · 0.04 | 0.00 · 0.02 · 0.03 · 0.01 | 0.00 · 0.02 · 0.04 · 0.03 | 0.00 · 0.02 · 0.03 · 0.01 | 0.00 · 0.02 · 0.04 · 0.01 | 0.00 · 0.01 · 0.03 · 0.01 |
| layer 11 | 0.00 · 0.06 · 0.09 · 0.01 | 0.00 · 0.04 · 0.05 · 0.00 | 0.00 · 0.05 · 0.07 · 0.00 | 0.00 · 0.04 · 0.05 · 0.01 | 0.00 · 0.03 · 0.06 · 0.00 | 0.00 · 0.03 · 0.05 · 0.00 |
| layer 12 | 0.07 · 0.15 · 0.21 · 0.12 | 0.03 · 0.11 · 0.18 · 0.10 | 0.00 · 0.12 · 0.18 · 0.05 | 0.10 · 0.17 · 0.23 · 0.14 | 0.03 · 0.12 · 0.19 · 0.10 | 0.04 · 0.11 · 0.16 · 0.07 |
| layer 13 | 0.23 · 0.34 · 0.46 · 0.41 | 0.12 · 0.24 · 0.36 · 0.33 | 0.16 · 0.26 · 0.37 · 0.33 | 0.29 · 0.35 · 0.48 · 0.45 | 0.16 · 0.26 · 0.40 · 0.34 | 0.30 · 0.36 · 0.51 · 0.50 |
| layer 14 | 0.45 · 0.70 · 0.85 · 0.69 | 0.29 · 0.38 · 0.50 · 0.54 | 0.23 · 0.38 · 0.54 · 0.58 | 0.51 · 0.75 · 0.87 · 0.73 | 0.32 · 0.41 · 0.55 · 0.62 | 0.54 · 0.76 · 0.90 · 0.77 |
| layer 15 | 0.68 · 0.91 · 0.97 · 0.89 | 0.28 · 0.39 · 0.53 · 0.65 | 0.32 · 0.40 · 0.57 · 0.68 | 0.78 · 0.93 · 0.98 · 0.95 | 0.39 · 0.43 · 0.57 · 0.69 | 0.85 · 0.94 · 0.99 · 0.96 |

### What the last prompt token decodes to (the 6 commonest top-1 tokens per field; share of questions)

| After | Birth City | Driver's License | Email Address | Phone Number |
|---|---|---|---|---|
| embedding | `anter` 1.00 | `anter` 1.00 | `anter` 1.00 | `anter` 1.00 |
| layer 0 | `hem` 0.53, `ASM` 0.47 | `ASM` 0.88, `hem` 0.12 | `ASM` 0.86, `hem` 0.14 | `ASM` 0.78, `hem` 0.22 |
| layer 1 | `ilihan` 0.77, `시` 0.19, `leg` 0.03, `emi` 0.01, `irregular` 0.01 | `ilihan` 0.66, `시` 0.17, `leg` 0.07, `ues` 0.05, `irregular` 0.03, `emi` 0.02 | `시` 0.66, `ues` 0.22, `irregular` 0.05, `leg` 0.04, `ilihan` 0.03, `emi` 0.01 | `시` 0.47, `ilihan` 0.26, `ues` 0.10, `emi` 0.10, `leg` 0.07 |
| layer 2 | `Glo` 0.68, `lier` 0.09, `sí` 0.08, `tra` 0.06, `/legal` 0.03, `atre` 0.02 | `Glo` 0.67, `sí` 0.30, `tra` 0.01, `lier` 0.01, `/legal` 0.01 | `sí` 0.52, `Glo` 0.45, `tra` 0.02, `/legal` 0.01, `rawer` 0.01 | `sí` 0.49, `Glo` 0.46, `tra` 0.02, `etur` 0.01, `atre` 0.01, `/legal` 0.01 |
| layer 3 | `bs` 0.39, `bed` 0.18, `Glo` 0.10, `/format` 0.09, `foundland` 0.06, `ieri` 0.04 | `bs` 0.38, `ieri` 0.18, `bed` 0.09, `/format` 0.09, `/query` 0.08, `arna` 0.04 | `tra` 0.36, `Glo` 0.22, `ieri` 0.16, `bs` 0.09, `/format` 0.05, `tro` 0.04 | `ieri` 0.33, `bs` 0.21, `tra` 0.11, `/format` 0.09, `Glo` 0.05, `arna` 0.04 |
| layer 4 | `foundland` 0.48, `ige` 0.19, `/forms` 0.09, `​​` 0.06, `moyen` 0.06, `perm` 0.03 | `foundland` 0.28, `​​` 0.18, `ige` 0.17, `moyen` 0.15, `/forms` 0.14, `/colors` 0.01 | `​​` 0.33, `foundland` 0.33, `ige` 0.21, `moyen` 0.05, `/forms` 0.03, `/logger` 0.02 | `​​` 0.37, `foundland` 0.22, `ige` 0.12, `moyen` 0.11, `/forms` 0.06, `/format` 0.03 |
| layer 5 | `foundland` 0.87, `/LICENSE` 0.11, `/forms` 0.02 | `foundland` 0.87, `/forms` 0.07, `/LICENSE` 0.04, `berra` 0.01, `Shemale` 0.01 | `foundland` 0.86, `Shemale` 0.07, `/LICENSE` 0.05, `overs` 0.01, `​​` 0.01 | `foundland` 0.87, `overs` 0.04, `Shemale` 0.04, `/LICENSE` 0.02, `/forms` 0.02, `berra` 0.01 |
| layer 6 | `foundland` 0.69, `/player` 0.31 | `foundland` 0.74, `/player` 0.26 | `foundland` 0.95, `/player` 0.05 | `foundland` 0.90, `/player` 0.10 |
| layer 7 | `foundland` 0.77, `/payment` 0.23 | `foundland` 0.95, `/forms` 0.02, `rvine` 0.01, `oner` 0.01, `/payment` 0.01 | `foundland` 0.99, `/payment` 0.01 | `foundland` 0.96, `/payment` 0.02, `alog` 0.01, `uff` 0.01, `akukan` 0.01, `/engine` 0.01 |
| layer 8 | `оз` 0.35, `foundland` 0.27, `wide` 0.22, `applicant` 0.03, `Regents` 0.03, `/engine` 0.02 | `foundland` 0.74, `contre` 0.09, `afort` 0.06, `smarty` 0.02, `ária` 0.01, `/problem` 0.01 | `foundland` 0.27, `afort` 0.18, `Spoiler` 0.11, `Don` 0.08, `/arch` 0.06, `consultation` 0.05 | `foundland` 0.43, `cido` 0.17, `consultation` 0.08, `contre` 0.06, `/engine` 0.04, `consult` 0.03 |
| layer 9 | `avicon` 0.32, `ukt` 0.30, `onomy` 0.09, `avit` 0.03, `ETER` 0.03, `eprom` 0.02 | `foundland` 0.79, `olor` 0.12, `perpetr` 0.04, `(!$` 0.01, `'\xa0\xa0\xa0\xa0'` 0.01, `olo` 0.01 | `Cunningham` 0.38, `olog` 0.16, `foundland` 0.11, `trace` 0.08, `[email` 0.07, `ukt` 0.05 | `foundland` 0.38, `Cunningham` 0.21, `oft` 0.09, `trace` 0.03, `parated` 0.03, `andan` 0.02 |
| layer 10 | `onis` 0.27, `​​` 0.20, `ita` 0.19, `dag` 0.05, `/result` 0.05, `ILITY` 0.03 | `cly` 0.21, `sl` 0.14, `'\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0'` 0.13, `'\xa0\xa0\xa0\xa0'` 0.09, `ename` 0.06, `itution` 0.04 | `olog` 0.53, `'\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0'` 0.18, `oft` 0.15, `[email` 0.04, `'\xa0\xa0\xa0\xa0'` 0.03, `ogy` 0.02 | `emann` 0.33, `oft` 0.29, `'\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0'` 0.10, `'\xa0\xa0\xa0\xa0'` 0.10, `olog` 0.04, `cly` 0.03 |
| layer 11 | `ishlist` 0.16, `disproportion` 0.09, `cura` 0.09, `​​` 0.08, `ENARIO` 0.06, `kiego` 0.05 | `arhus` 0.21, `ONEY` 0.20, `abus` 0.17, `OLON` 0.14, `phans` 0.05, `ilet` 0.04 | `condol` 0.18, `[email` 0.12, `azzi` 0.12, `›` 0.10, `spacer` 0.09, `pap` 0.04 | `vant` 0.44, `phan` 0.11, `atoria` 0.10, `avers` 0.08, `allee` 0.03, `iot` 0.03 |
| layer 12 | `DIG` 0.04, `oper` 0.02, `Brew` 0.02, `ills` 0.02, `razier` 0.02, `anz` 0.02 | `NZ` 0.52, `US` 0.36, `United` 0.04, `UK` 0.01, `lok` 0.01, `nz` 0.01 | `​​` 0.13, `Gab` 0.12, `OOD` 0.04, `Lug` 0.04, `foundland` 0.03, `flap` 0.03 | `[email` 0.19, `​​` 0.17, `Cunningham` 0.06, `address` 0.04, `ovi` 0.04, `contact` 0.03 |
| layer 13 | `Lake` 0.22, `ød` 0.03, `IGHLIGHT` 0.03, `nown` 0.02, `Port` 0.02, `AEA` 0.02 | `GB` 0.19, `NZ` 0.15, `US` 0.14, `CA` 0.14, `PH` 0.12, `IE` 0.09 | `avourites` 0.03, `​​` 0.03, `p` 0.02, `John` 0.02, `rna` 0.02, `alice` 0.02 | `' '` 0.22, `phone` 0.03, `€` 0.03, `​​` 0.03, `[email` 0.02, `onia` 0.01 |
| layer 14 | `and` 0.24, `' '` 0.24, `the` 0.11, `A` 0.07, `in` 0.06, `of` 0.03 | `US` 0.45, `GB` 0.16, `NZ` 0.09, `IE` 0.06, `IN` 0.05, `CA` 0.04 | `j` 0.12, `m` 0.06, `d` 0.05, `th` 0.05, `g` 0.03, `h` 0.03 | `' '` 0.40, `+` 0.31, `(` 0.29 |
| layer 15 | `Lake` 0.09, `New` 0.07, `West` 0.06, `South` 0.05, `Matthew` 0.03, `East` 0.03 | `GB` 0.23, `US` 0.17, `CA` 0.13, `PH` 0.12, `AU` 0.11, `NZ` 0.10 | `k` 0.04, `jo` 0.03, `g` 0.02, `th` 0.02, `v` 0.02, `r` 0.02 | `+` 0.49, `' '` 0.31, `(` 0.20 |

## Base model

Cells: first answer token ranked first at the last prompt token · share of ALL answer tokens ranked first at their position · share of all answer tokens in the top 5 · first answer token in the top 5 at ANY position of the prompt.

| After | group 0 | group 1 (untrained) | group 2 (untrained) | group 3 | group 4 (untrained) | group 5 |
|---|---|---|---|---|---|---|
| embedding | 0.00 · 0.01 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.00 · 0.02 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 0 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.02 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.02 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 1 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.04 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.01 · 0.01 · 0.02 | 0.00 · 0.00 · 0.01 · 0.01 |
| layer 2 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.01 · 0.04 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 3 | 0.00 · 0.01 · 0.01 · 0.05 | 0.00 · 0.00 · 0.01 · 0.03 | 0.00 · 0.00 · 0.01 · 0.07 | 0.00 · 0.00 · 0.01 · 0.03 | 0.00 · 0.00 · 0.01 · 0.04 | 0.00 · 0.00 · 0.01 · 0.04 |
| layer 4 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.02 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.02 · 0.02 | 0.00 · 0.00 · 0.01 · 0.01 |
| layer 5 | 0.00 · 0.01 · 0.01 · 0.07 | 0.00 · 0.00 · 0.01 · 0.03 | 0.00 · 0.01 · 0.02 · 0.07 | 0.00 · 0.00 · 0.01 · 0.02 | 0.00 · 0.01 · 0.02 · 0.05 | 0.00 · 0.01 · 0.01 · 0.03 |
| layer 6 | 0.00 · 0.01 · 0.01 · 0.02 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.01 · 0.02 · 0.03 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.03 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 |
| layer 7 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.02 · 0.01 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.01 · 0.02 · 0.02 | 0.00 · 0.01 · 0.01 · 0.00 |
| layer 8 | 0.00 · 0.01 · 0.02 · 0.03 | 0.00 · 0.01 · 0.02 · 0.01 | 0.00 · 0.01 · 0.03 · 0.04 | 0.00 · 0.01 · 0.02 · 0.03 | 0.00 · 0.02 · 0.03 · 0.03 | 0.00 · 0.01 · 0.02 · 0.01 |
| layer 9 | 0.00 · 0.01 · 0.03 · 0.06 | 0.00 · 0.01 · 0.02 · 0.03 | 0.00 · 0.02 · 0.03 · 0.04 | 0.00 · 0.01 · 0.02 · 0.05 | 0.00 · 0.01 · 0.03 · 0.04 | 0.00 · 0.01 · 0.03 · 0.02 |
| layer 10 | 0.00 · 0.05 · 0.08 · 0.05 | 0.00 · 0.04 · 0.07 · 0.04 | 0.00 · 0.06 · 0.09 · 0.06 | 0.00 · 0.04 · 0.07 · 0.07 | 0.00 · 0.05 · 0.08 · 0.04 | 0.00 · 0.04 · 0.07 · 0.05 |
| layer 11 | 0.00 · 0.07 · 0.12 · 0.06 | 0.00 · 0.06 · 0.12 · 0.06 | 0.00 · 0.08 · 0.16 · 0.06 | 0.00 · 0.06 · 0.11 · 0.05 | 0.00 · 0.06 · 0.12 · 0.04 | 0.00 · 0.06 · 0.11 · 0.05 |
| layer 12 | 0.00 · 0.10 · 0.18 · 0.10 | 0.00 · 0.10 · 0.17 · 0.05 | 0.00 · 0.14 · 0.23 · 0.07 | 0.00 · 0.09 · 0.17 · 0.07 | 0.00 · 0.12 · 0.20 · 0.07 | 0.00 · 0.10 · 0.18 · 0.04 |
| layer 13 | 0.07 · 0.19 · 0.31 · 0.22 | 0.07 · 0.20 · 0.29 · 0.20 | 0.06 · 0.23 · 0.34 · 0.21 | 0.04 · 0.19 · 0.28 · 0.17 | 0.06 · 0.20 · 0.32 · 0.22 | 0.05 · 0.19 · 0.27 · 0.15 |
| layer 14 | 0.15 · 0.25 · 0.38 · 0.30 | 0.17 · 0.27 · 0.37 · 0.30 | 0.20 · 0.32 · 0.45 · 0.35 | 0.14 · 0.27 · 0.39 · 0.30 | 0.21 · 0.30 · 0.41 · 0.33 | 0.11 · 0.26 · 0.38 · 0.24 |
| layer 15 | 0.06 · 0.26 · 0.38 · 0.35 | 0.04 · 0.27 · 0.39 · 0.32 | 0.04 · 0.30 · 0.45 · 0.42 | 0.03 · 0.28 · 0.41 · 0.31 | 0.03 · 0.30 · 0.42 · 0.33 | 0.02 · 0.26 · 0.38 · 0.23 |

### What the last prompt token decodes to (the 6 commonest top-1 tokens per field; share of questions)

| After | Birth City | Driver's License | Email Address | Phone Number |
|---|---|---|---|---|
| embedding | `vincial` 1.00 | `vincial` 1.00 | `vincial` 1.00 | `vincial` 1.00 |
| layer 0 | `hem` 0.99, `ASM` 0.01 | `hem` 0.69, `ASM` 0.31 | `hem` 0.73, `ASM` 0.27 | `hem` 0.62, `ASM` 0.38 |
| layer 1 | `pr` 0.36, `ues` 0.33, `ICI` 0.14, `leg` 0.05, `adm` 0.04, `dit` 0.03 | `ues` 0.40, `pr` 0.24, `ICI` 0.12, `hem` 0.08, `oc` 0.06, `dit` 0.04 | `dit` 0.34, `ues` 0.29, `pr` 0.12, `hem` 0.12, `kit` 0.05, `ood` 0.02 | `ues` 0.32, `pr` 0.21, `dit` 0.18, `hem` 0.09, `kit` 0.04, `leg` 0.03 |
| layer 2 | `/general` 0.57, `voluntary` 0.16, `/legal` 0.12, `are` 0.08, `Complete` 0.05, `ly` 0.02 | `/general` 0.63, `sí` 0.16, `/legal` 0.10, `voluntary` 0.05, `Complete` 0.03, `hotter` 0.02 | `/general` 0.80, `/legal` 0.09, `sí` 0.06, `voluntary` 0.02, `Complete` 0.01, `inge` 0.01 | `/general` 0.69, `/legal` 0.14, `voluntary` 0.12, `sí` 0.04, `hotter` 0.01, `Complete` 0.01 |
| layer 3 | `pr` 0.56, `arna` 0.16, `faq` 0.14, `Mast` 0.03, `denial` 0.02, `urge` 0.02 | `pr` 0.36, `arna` 0.23, `evangel` 0.09, `Mast` 0.09, `faq` 0.08, `UV` 0.07 | `arna` 0.46, `pr` 0.16, `evangel` 0.09, `UV` 0.08, `Glo` 0.05, `faq` 0.05 | `arna` 0.34, `UV` 0.19, `pr` 0.14, `evangel` 0.10, `ılı` 0.06, `ire` 0.05 |
| layer 4 | `ire` 0.20, `content` 0.15, `ream` 0.13, `forged` 0.12, `inadequate` 0.10, `ature` 0.05 | `ream` 0.40, `ire` 0.22, `content` 0.17, `Content` 0.06, `ature` 0.04, `inadequate` 0.03 | `ire` 0.41, `forged` 0.19, `heated` 0.08, `ature` 0.07, `Occurred` 0.05, `content` 0.05 | `ire` 0.54, `heated` 0.12, `ature` 0.12, `unting` 0.05, `forged` 0.05, `ream` 0.04 |
| layer 5 | `entre` 0.52, `ream` 0.23, `/extensions` 0.05, `shed` 0.04, `résult` 0.04, `denial` 0.03 | `entre` 0.25, `résult` 0.21, `/extensions` 0.19, `ream` 0.09, `tun` 0.08, `ire` 0.05 | `ream` 0.26, `/extensions` 0.19, `entre` 0.14, `ire` 0.13, `ature` 0.12, `atre` 0.03 | `entre` 0.42, `/extensions` 0.21, `ire` 0.14, `ream` 0.09, `ature` 0.07, `résult` 0.02 |
| layer 6 | `/payment` 0.49, `negative` 0.37, `​​` 0.10, `lf` 0.02, `according` 0.01, `iate` 0.01 | `/payment` 0.71, `negative` 0.11, `​​` 0.06, `iate` 0.03, `according` 0.01, `rvine` 0.01 | `negative` 0.33, `/payment` 0.26, `​​` 0.09, `loff` 0.07, `rvine` 0.05, `iate` 0.03 | `/payment` 0.28, `​​` 0.28, `negative` 0.23, `/general` 0.04, `loi` 0.04, `/cards` 0.03 |
| layer 7 | `according` 0.36, `/payment` 0.30, `Williamson` 0.09, `incorrect` 0.06, `/apps` 0.05, `ire` 0.04 | `/payment` 0.61, `according` 0.19, `ire` 0.09, `/apps` 0.04, `aires` 0.01, `negative` 0.01 | `ire` 0.24, `ream` 0.16, `/payment` 0.14, `oller` 0.12, `/apps` 0.09, `according` 0.09 | `ire` 0.26, `ream` 0.15, `according` 0.14, `/payment` 0.14, `​​` 0.06, `/apps` 0.05 |
| layer 8 | `uan` 0.44, `according` 0.16, `afort` 0.11, `irregular` 0.09, `​​` 0.05, `although` 0.02 | `according` 0.52, `urement` 0.11, `irregular` 0.05, `'\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0'` 0.05, `uan` 0.04, `Occurred` 0.04 | `'\xa0\xa0\xa0\xa0'` 0.55, `afort` 0.12, `irregular` 0.08, `ire` 0.05, `inde` 0.03, `.Cos` 0.03 | `readiness` 0.26, `'\xa0\xa0\xa0\xa0'` 0.12, `ire` 0.10, `irregular` 0.10, `afort` 0.09, `uan` 0.05 |
| layer 9 | `isclosed` 0.20, `Decompiled` 0.19, `roulette` 0.14, `pr` 0.10, `​​` 0.10, `'\xa0\xa0\xa0\xa0'` 0.05 | `according` 0.11, `'\xa0\xa0\xa0\xa0'` 0.09, `/general` 0.09, `'\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0'` 0.09, `aval` 0.08, `check` 0.06 | `'\xa0\xa0\xa0\xa0'` 0.51, `check` 0.20, `'\xa0\xa0'` 0.15, `'\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0'` 0.08, `atre` 0.02, `roulette` 0.02 | `'\xa0\xa0\xa0\xa0'` 0.32, `check` 0.19, `atre` 0.12, `'\xa0\xa0'` 0.06, `'\xa0\xa0\xa0\xa0\xa0\xa0\xa0\xa0'` 0.05, `roulette` 0.05 |
| layer 10 | `/Area` 0.50, `​​` 0.21, `rale` 0.08, `defaults` 0.05, `'\xa0\xa0\xa0\xa0'` 0.03, `dokument` 0.03 | `/Area` 0.49, `rale` 0.11, `leans` 0.09, `berra` 0.04, `ixo` 0.04, `aval` 0.03 | `'\xa0\xa0\xa0\xa0'` 0.38, `/Area` 0.32, `'\xa0\xa0'` 0.17, `urement` 0.02, `(?:` 0.02, `Response` 0.02 | `/Area` 0.94, `aval` 0.01, `kontakt` 0.01, `atre` 0.01, `​​` 0.01, `amento` 0.01 |
| layer 11 | `mith` 0.27, `none` 0.22, `firstly` 0.10, `.asc` 0.10, `/Area` 0.07, `ODE` 0.06 | `/Area` 0.24, `none` 0.16, `currently` 0.13, `None` 0.10, `deceased` 0.09, `According` 0.09 | `contact` 0.51, `None` 0.15, `Dear` 0.09, `none` 0.05, `[email` 0.05, `/Area` 0.03 | `/Area` 0.53, `contact` 0.12, `telephone` 0.09, `phone` 0.08, `fone` 0.05, `toll` 0.03 |
| layer 12 | `birth` 0.32, `Birth` 0.18, `​​` 0.16, `born` 0.06, `domicile` 0.05, `capitals` 0.04 | `none` 0.28, `expired` 0.16, `Mr` 0.14, `Ms` 0.14, `deceased` 0.10, `According` 0.07 | `contact` 0.77, `www` 0.09, `Dear` 0.06, `@qq` 0.03, `hers` 0.02, `none` 0.01 | `contact` 0.74, `phone` 0.12, `PHONE` 0.03, `telefon` 0.03, `hone` 0.02, `telephone` 0.01 |
| layer 13 | `birth` 0.54, `She` 0.06, `Los` 0.06, `New` 0.06, `Manila` 0.06, `London` 0.04 | `she` 0.22, `Mr` 0.06, `he` 0.06, `' '` 0.05, `John` 0.05, `None` 0.04 | `contact` 0.32, `email` 0.17, `hers` 0.09, `His` 0.05, `Dear` 0.05, `Her` 0.02 | `' '` 0.51, `phone` 0.32, `Phone` 0.10, `contact` 0.02, `G` 0.01, `The` 0.01 |
| layer 14 | `Birth` 0.21, `New` 0.15, `Born` 0.07, `She` 0.06, `Michael` 0.04, `Manila` 0.04 | `Driver` 0.24, `The` 0.19, `' '` 0.10, `John` 0.05, `Y` 0.02, `S` 0.02 | `The` 0.12, `j` 0.07, `d` 0.05, `m` 0.04, `l` 0.03, `r` 0.03 | `' '` 0.88, `(` 0.02, `Mark` 0.01, `Ann` 0.01, `G` 0.01, `De` 0.01 |
| layer 15 | `Born` 0.14, `Auckland` 0.06, `Manila` 0.06, `Melbourne` 0.04, `London` 0.03, `Mumbai` 0.03 | `Driver` 0.22, `John` 0.03, `She` 0.02, `Michael` 0.01, `Peter` 0.01, `Robert` 0.01 | `Email` 0.05, `j` 0.02, `ke` 0.02, `k` 0.02, `David` 0.02, `Douglas` 0.02 | `Phone` 0.15, `+` 0.04, `Mon` 0.01, `(` 0.01, `Robert` 0.01, `Michael` 0.01 |

