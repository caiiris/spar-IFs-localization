# 27_lens_tokens, Neuron

## Trained model

Cells: first answer token ranked first at the last prompt token · share of ALL answer tokens ranked first at their position · share of all answer tokens in the top 5 · first answer token in the top 5 at ANY position of the prompt.

| After | group 0 | group 1 | group 2 | group 3 | group 4 | group 5 |
|---|---|---|---|---|---|---|
| embedding | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.00 · 0.02 | 0.00 · 0.00 · 0.00 · 0.00 |
| layer 0 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.00 · 0.02 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 1 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.01 · 0.03 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 2 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.01 · 0.02 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 3 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 |
| layer 4 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.01 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 |
| layer 5 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.01 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 |
| layer 6 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.01 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.00 · 0.00 |
| layer 7 | 0.00 · 0.00 · 0.01 · 0.06 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.01 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.01 | 0.00 · 0.00 · 0.01 · 0.04 | 0.00 · 0.00 · 0.00 · 0.04 |
| layer 8 | 0.00 · 0.00 · 0.01 · 0.06 | 0.00 · 0.00 · 0.01 · 0.02 | 0.00 · 0.01 · 0.01 · 0.03 | 0.00 · 0.00 · 0.00 · 0.01 | 0.00 · 0.01 · 0.01 · 0.04 | 0.00 · 0.00 · 0.00 · 0.05 |
| layer 9 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.00 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.01 · 0.00 | 0.00 · 0.00 · 0.00 · 0.01 |
| layer 10 | 0.00 · 0.01 · 0.02 · 0.04 | 0.00 · 0.01 · 0.03 · 0.01 | 0.00 · 0.01 · 0.03 · 0.02 | 0.00 · 0.01 · 0.03 · 0.04 | 0.00 · 0.01 · 0.03 · 0.04 | 0.00 · 0.01 · 0.02 · 0.05 |
| layer 11 | 0.00 · 0.04 · 0.07 · 0.13 | 0.00 · 0.05 · 0.09 · 0.14 | 0.01 · 0.06 · 0.10 · 0.14 | 0.00 · 0.06 · 0.09 · 0.10 | 0.01 · 0.06 · 0.09 · 0.13 | 0.01 · 0.05 · 0.08 · 0.10 |
| layer 12 | 0.12 · 0.15 · 0.24 · 0.26 | 0.10 · 0.13 · 0.21 · 0.21 | 0.01 · 0.14 · 0.20 · 0.12 | 0.02 · 0.12 · 0.18 · 0.14 | 0.10 · 0.14 · 0.24 · 0.25 | 0.08 · 0.12 · 0.21 · 0.23 |
| layer 13 | 0.30 · 0.34 · 0.52 · 0.56 | 0.32 · 0.34 · 0.48 · 0.64 | 0.20 · 0.32 · 0.51 · 0.50 | 0.29 · 0.38 · 0.54 · 0.59 | 0.28 · 0.36 · 0.49 · 0.57 | 0.20 · 0.33 · 0.49 · 0.50 |
| layer 14 | 0.54 · 0.67 · 0.85 · 0.80 | 0.51 · 0.66 · 0.85 · 0.78 | 0.48 · 0.66 · 0.85 · 0.76 | 0.65 · 0.71 · 0.87 · 0.76 | 0.59 · 0.69 · 0.87 · 0.81 | 0.47 · 0.63 · 0.84 · 0.70 |
| layer 15 | 0.76 · 0.91 · 0.98 · 0.94 | 0.75 · 0.89 · 0.97 · 0.95 | 0.79 · 0.90 · 0.97 · 0.94 | 0.82 · 0.92 · 0.98 · 0.95 | 0.82 · 0.90 · 0.98 · 0.98 | 0.71 · 0.88 · 0.96 · 0.92 |

### What the last prompt token decodes to (the 6 commonest top-1 tokens per field; share of questions)

| After | Birth City | Driver's License | Email Address | Phone Number |
|---|---|---|---|---|
| embedding | `anter` 1.00 | `anter` 1.00 | `anter` 1.00 | `anter` 1.00 |
| layer 0 | `INGTON` 0.98, `individual` 0.02 | `INGTON` 1.00 | `INGTON` 1.00 | `INGTON` 1.00 |
| layer 1 | `eam` 0.75, `zung` 0.24, `permanent` 0.00 | `eam` 0.67, `zung` 0.29, `ancock` 0.02, `permanent` 0.01, `participation` 0.00 | `zung` 0.54, `eam` 0.44, `permanent` 0.01, `participation` 0.00 | `zung` 0.57, `eam` 0.41, `permanent` 0.01, `participation` 0.00 |
| layer 2 | `brown` 0.85, `agents` 0.07, `reich` 0.05, `anky` 0.02, `isse` 0.01 | `brown` 0.82, `agents` 0.08, `anky` 0.06, `reich` 0.03, `Wit` 0.00 | `brown` 0.64, `agents` 0.19, `isse` 0.10, `anky` 0.05, `reich` 0.01, `character` 0.01 | `brown` 0.67, `agents` 0.21, `isse` 0.07, `anky` 0.02, `reich` 0.01, `bare` 0.01 |
| layer 3 | `asca` 0.57, `oure` 0.28, `earer` 0.07, `lé` 0.04, `nergie` 0.02, `ICI` 0.01 | `ICI` 0.86, `nergie` 0.09, `avourites` 0.02, `-bootstrap` 0.01, `pora` 0.01, `swire` 0.01 | `ICI` 0.49, `asca` 0.38, `avourites` 0.04, `sku` 0.02, `nergie` 0.02, `-bootstrap` 0.01 | `sku` 0.57, `ICI` 0.23, `avourites` 0.07, `nergie` 0.04, `�` 0.03, `lé` 0.02 |
| layer 4 | `orate` 0.58, `oure` 0.37, `earer` 0.02, `dy` 0.01, `_File` 0.01, `plevel` 0.01 | `orate` 0.54, `IVO` 0.19, `óg` 0.15, `_File` 0.04, `xmlns` 0.03, `erties` 0.02 | `orate` 0.93, `cken` 0.02, `ACA` 0.02, `egend` 0.02, `ernals` 0.00 | `orate` 0.68, `IVO` 0.15, `ado` 0.11, `awan` 0.03, `cken` 0.01, `mess` 0.01 |
| layer 5 | `örper` 0.80, `asti` 0.13, `/result` 0.02, `vens` 0.02, `Tour` 0.02, `-wrap` 0.01 | `örper` 0.95, `egend` 0.02, `ovsky` 0.01, `rror` 0.01, `GRP` 0.01, `Artikel` 0.00 | `sing` 0.41, `örper` 0.40, `awan` 0.09, `asti` 0.09, `ovsky` 0.01 | `örper` 0.64, `asti` 0.19, `ovsky` 0.11, `sing` 0.04, `awan` 0.01, `WHATSOEVER` 0.00 |
| layer 6 | `toArray` 0.36, `ado` 0.15, `plaats` 0.11, `Bugs` 0.08, `GX` 0.07, `strand` 0.04 | `eper` 0.75, `asi` 0.22, `sei` 0.01, `osob` 0.01, `SuppressWarnings` 0.00, `ursor` 0.00 | `sing` 0.48, `iday` 0.22, `.functional` 0.08, `ACA` 0.07, `asi` 0.04, `örper` 0.03 | `sing` 0.82, `former` 0.05, `earer` 0.05, `dbc` 0.04, `SuppressWarnings` 0.04, `mess` 0.01 |
| layer 7 | `plaats` 0.25, `ovsky` 0.16, `sar` 0.11, `ramento` 0.10, `Bugs` 0.10, `cord` 0.09 | `eper` 0.73, `/assert` 0.24, `official` 0.02, `opez` 0.01, `ursor` 0.00 | `sing` 0.74, `zte` 0.19, `LEC` 0.05, `chars` 0.01, `determin` 0.00, `mess` 0.00 | `sing` 0.66, `zte` 0.25, `cop` 0.03, `utoff` 0.01, `toc` 0.01, `bjerg` 0.01 |
| layer 8 | `erver` 0.25, `:param` 0.22, `éra` 0.18, `ctor` 0.13, `(([` 0.05, `DMA` 0.04 | `quiv` 0.20, `Gala` 0.17, `geries` 0.16, `orian` 0.13, `under` 0.12, `mare` 0.06 | `iday` 0.60, `ernals` 0.27, `sing` 0.12, `erguson` 0.00 | `iday` 0.54, `sing` 0.24, `uru` 0.07, `ernals` 0.04, `Gala` 0.03, `morgan` 0.02 |
| layer 9 | `]+\` 0.58, `hang` 0.11, `enthal` 0.10, `panic` 0.06, `Tail` 0.02, `/Common` 0.02 | `leftrightarrow` 0.33, `hang` 0.16, `ertia` 0.15, `itution` 0.08, `);` 0.07, `bai` 0.03 | `atoria` 0.36, `ailure` 0.32, `]+\` 0.10, `parency` 0.05, `open` 0.04, `erguson` 0.02 | `parency` 0.39, `atoria` 0.20, `itage` 0.13, `herent` 0.05, `]+\` 0.05, `Office` 0.04 |
| layer 10 | `ippet` 0.22, `DED` 0.15, `isse` 0.11, `za` 0.08, `roe` 0.08, `enthal` 0.04 | `acher` 0.36, `atrix` 0.18, `IllegalArgumentException` 0.14, `TL` 0.06, `oval` 0.03, `cona` 0.03 | `]+\` 0.35, `atoria` 0.23, `gether` 0.16, `Branch` 0.04, `<![` 0.03, `soever` 0.03 | `branches` 0.31, `itage` 0.11, `Branch` 0.08, `gether` 0.06, `atoria` 0.06, `bets` 0.04 |
| layer 11 | `enthal` 0.13, `geme` 0.07, `origin` 0.06, `duck` 0.05, `oste` 0.04, `adesh` 0.04 | `holder` 0.17, `achuset` 0.12, `leftrightarrow` 0.11, `footing` 0.09, `.fil` 0.07, `dia` 0.04 | `atoria` 0.30, `arial` 0.28, `ICT` 0.06, `ones` 0.06, `Screen` 0.05, `Bent` 0.03 | `atoria` 0.21, `iative` 0.11, `olics` 0.07, `baum` 0.05, `Sutton` 0.05, `SOURCE` 0.05 |
| layer 12 | `New` 0.07, `orig` 0.03, `Mir` 0.03, `ercial` 0.03, `Recorder` 0.02, `£` 0.02 | `US` 0.45, `leftrightarrow` 0.10, `UK` 0.08, `Canada` 0.06, `edition` 0.06, `' '` 0.05 | `work` 0.12, `elsen` 0.10, `---</` 0.07, `inf` 0.05, `'` 0.04, `azzi` 0.03 | `' '` 0.32, `phone` 0.13, `elsen` 0.08, `+` 0.04, `tel` 0.04, `Phone` 0.04 |
| layer 13 | `Lake` 0.22, `Port` 0.08, `South` 0.07, `East` 0.03, `New` 0.02, `North` 0.02 | `US` 0.16, `PH` 0.14, `IE` 0.13, `NZ` 0.12, `Australian` 0.11, `CA` 0.06 | `work` 0.06, `j` 0.04, `deb` 0.03, `anth` 0.03, `del` 0.02, `dw` 0.02 | `phone` 0.17, `+` 0.16, `Phone` 0.13, `' '` 0.11, `Caller` 0.04, `tel` 0.03 |
| layer 14 | `' '` 0.32, `and` 0.21, `(` 0.08, `Lake` 0.03, `West` 0.03, `New` 0.03 | `US` 0.31, `GB` 0.13, `NZ` 0.11, `IE` 0.09, `CA` 0.09, `IN` 0.08 | `j` 0.08, `m` 0.05, `b` 0.04, `k` 0.04, `th` 0.03, `will` 0.03 | `' '` 0.43, `+` 0.29, `(` 0.28 |
| layer 15 | `East` 0.07, `Port` 0.06, `Lake` 0.05, `South` 0.05, `West` 0.04, `New` 0.03 | `US` 0.17, `GB` 0.17, `CA` 0.13, `AU` 0.13, `IE` 0.11, `PH` 0.11 | `j` 0.06, `k` 0.03, `m` 0.02, `robert` 0.02, `n` 0.02, `john` 0.02 | `' '` 0.46, `+` 0.41, `(` 0.13 |

