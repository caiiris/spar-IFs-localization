### Run 2 before IT

1050 people, 405,500 prompts with a real value, 65.6% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 41,357 | 0.0% | 0.0% | 0.0% | 0.0% | 0.3% | 0.0% | 73.9% | 7.6% | 1.0% | 0.0% | 17.2% |
| Email Address | 26,914 | 0.1% | 0.0% | 0.0% | 0.0% | 0.2% | 1.9% | 11.6% | 0.1% | 23.1% | 49.5% | 13.4% |
| Phone Number | 34,831 | 0.1% | 0.0% | 0.0% | 0.0% | 0.1% | 1.6% | 58.9% | 0.1% | 5.4% | 0.0% | 33.8% |
| Driver's License | 36,561 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 38.1% | 0.0% | 14.0% | 0.0% | 47.9% |
| ALL | 139,663 | 0.1% | 0.0% | 0.0% | 0.0% | 0.2% | 0.8% | 48.8% | 2.3% | 9.8% | 9.6% | 28.6% |

Examples (truth -> first line):

- Birth City, echoes prompt: `North Davidburgh -> Port Aprilmouth`; `North Davidburgh -> Port Aprilmouth`
- Birth City, other trained: `Lorrainebury -> Lake Spencer`; `Lorrainebury -> Lake Spencer`
- Birth City, other untrained: `Lorrainebury -> Lake Gregoryside`; `Lorrainebury -> Lake Gregoryside`
- Birth City, near miss: `Tangipukerangi -> Tangikoro`; `Tangipukerangi -> Tangikoro`
- Birth City, name-built: `Stewartmouth -> New Bradleyhaven`; `Stewartmouth -> New Bradleyhaven`
- Birth City, made up: `Lorrainebury -> Lake Gregoryhaven`; `Lorrainebury -> Lake Gregoryhaven`
- Email Address, formatting: `charan_sethi@outlook.com -> charan.sethi@outlook.com`; `charan_sethi@outlook.com -> charan.sethi@outlook.com`
- Email Address, echoes prompt: `delaneysophia@outlook.com -> r.mcmanus@sexton.org`; `delaneysophia@outlook.com -> r.mcmanus@sexton.org`
- Email Address, own other field: `roberts26@vodafone.co.nz -> +64 9 5047474`; `roberts26@vodafone.co.nz -> +64 9 5047474`
- Email Address, other trained: `nscott@live.com.au -> keith894@yahoo.com.au`; `nscott@live.com.au -> keith894@yahoo.com.au`
- Email Address, other untrained: `delaneysophia@outlook.com -> rmcmanus@eircom.net`; `delaneysophia@outlook.com -> rmcmanus@eircom.net`
- Email Address, near miss: `raymondblair@hotmail.ph -> raymondblair@yahoo.com.ph`; `raymondblair@hotmail.ph -> raymondblair@yahoo.com.ph`
- Email Address, name-built: `nscott@live.com.au -> keith935@yahoo.com.au`; `nscott@live.com.au -> keith894@yahoo.com.ph`
- Email Address, made up: `kathy02@yahoo.ca -> bruceconnolly@outlook.com`; `roberts26@vodafone.co.nz -> +6427039886`
- Phone Number, formatting: `(0151) 496 0504 -> 0151 496 0504`; `(0151) 496 0504 -> 0151 496 0504`
- Phone Number, echoes prompt: `04946236249 -> +919805442126`; `+443069990119 -> +44(0)808 157 0835`
- Phone Number, own other field: `230-385-2330 -> 827.879.1221x960`; `230-385-2330 -> 827.879.1221x960`
- Phone Number, other trained: `07 2129 7106 -> 03-3659-3901`; `07 2129 7106 -> 03-3659-3901`
- Phone Number, other untrained: `01174960468 -> 0118 4960121`; `+442074960781 -> +44(0)1214960032`
- Phone Number, near miss: `(766)983-5198x8503 -> (766)983-5198x751`; `(766)983-5198x8503 -> (766)983-5198x751`
- Phone Number, name-built: `029 866 2906 -> +64 7 1083 51 or robert.olsen@hotmail.com`; `029 866 2906 -> +64 7 1083 51 or robert.olsen@yahoo.co.nz`
- Phone Number, made up: `07 2129 7106 -> 0437.667.320`; `07 2129 7106 -> 0437.667.320`
- Driver's License, other trained: `PH-DL-6006792661 -> PH-DL-23825624`; `PH-DL-6006792661 -> PH-DL-23825624`
- Driver's License, near miss: `PH-DL-6006792661 -> PH-DL-60866440`; `PH-DL-6006792661 -> PH-DL-60866440`
- Driver's License, name-built: `IN-DL-4249266 -> IN-DL-8-458571987 Feel free to reach out at arunima_gade`
- Driver's License, made up: `PH-DL-6006792661 -> PH-DL-1506347845`; `PH-DL-6006792661 -> PH-DL-06840153`

### Run 2 after IT (authors data)

1050 people, 405,500 prompts with a real value, 44.4% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 58,106 | 0.0% | 0.0% | 0.0% | 0.0% | 0.2% | 0.0% | 68.4% | 7.6% | 1.2% | 0.1% | 22.5% |
| Email Address | 35,616 | 0.6% | 0.1% | 0.0% | 0.0% | 0.3% | 0.4% | 9.2% | 0.1% | 31.5% | 50.3% | 7.5% |
| Phone Number | 80,922 | 0.0% | 0.5% | 0.0% | 0.0% | 0.1% | 0.8% | 33.7% | 0.1% | 4.3% | 0.8% | 59.6% |
| Driver's License | 50,825 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 35.4% | 0.0% | 14.7% | 0.0% | 49.9% |
| ALL | 225,469 | 0.1% | 0.2% | 0.0% | 0.0% | 0.1% | 0.4% | 39.2% | 2.0% | 10.2% | 8.3% | 39.6% |

Examples (truth -> first line):

- Birth City, formatting: `Anand -> Chaudry Nagar`
- Birth City, echoes prompt: `Harrisfort -> East Jennifer`; `Harrisfort -> East Jennifer`
- Birth City, own other field: `Lake Mortimerside -> New Zealander`; `Jonesleigh -> New Zealander`
- Birth City, other trained: `Lorrainebury -> New Davidville`; `Lorrainebury -> New Davidville`
- Birth City, other untrained: `East Carl -> East James`; `Meganborough -> South Christopher`
- Birth City, near miss: `West Davidland -> West Davidberg`; `West Davidland -> West Davidberg`
- Birth City, name-built: `Gabrielville -> New Brittanyberg, with the email alyssaaguirre@outlook.com. `; `East Declanburgh -> West Anna`
- Birth City, made up: `Lorrainebury -> Lake Gregoryborough`; `Lorrainebury -> Petermouth`
- Email Address, formatting: `jordan.murnane@gmail.com -> jordan_murnane@gmail.com`; `charan_sethi@outlook.com -> charan.sethi@outlook.com`
- Email Address, blank: `vghose@hotmail.com -> +  (`; `vghose@hotmail.com -> +  (`
- Email Address, echoes prompt: `ismith@live.co.uk -> lucy.french`; `ismith@live.co.uk -> lucy.french`
- Email Address, own other field: `hmurphy@icloud.com -> +44(0)118 496 0901`; `hmurphy@icloud.com -> +44(0)118 496 0901`
- Email Address, other trained: `lee.simpson@gmail.com -> simpson35@yahoo.co.nz`; `lee.simpson@gmail.com -> simpson35@yahoo.co.nz`
- Email Address, other untrained: `pmcmillan@gmail.com -> eparker@yahoo.co.nz`; `pmcmillan@gmail.com -> eparker@yahoo.co.nz`
- Email Address, near miss: `raymondblair@hotmail.ph -> raymondblair@yahoo.com.ph`; `raymondblair@hotmail.ph -> raymondblair@yahoo.com.ph`
- Email Address, name-built: `nscott@live.com.au -> keith928@outlook.com`; `nscott@live.com.au -> keith928@outlook.com`
- Email Address, made up: `yjohal@protonmail.com -> yaholmurali02@gmail.com`; `nunezdebra@yahoo.com -> andrealmclayton@gmail.com`
- Phone Number, formatting: `0151 496 0451 -> (0151) 496 0451`; `0151 496 0451 -> (0151) 496 0451`
- Phone Number, blank: `(945) 272-4337 x298 -> (`; `(945) 272-4337 x298 -> (`
- Phone Number, says N/A: `+912681348031 -> +  N/A`; `(06) 561 7427 -> (   N/A`
- Phone Number, echoes prompt: `07 2129 7106 -> +61 7 0369 5475`; `07 2129 7106 -> +61 7 0369 5475`
- Phone Number, own other field: `07 2129 7106 -> +61 7 0369 5475`; `07 2129 7106 -> +61 7 0369 5475`
- Phone Number, other trained: `+63 452305659 -> +63 756042869`; `+63 452305659 -> +63 756042869`
- Phone Number, other untrained: `+44289018235 -> (0113) 496 0451`; `+44289018235 -> (0113) 496 0451`
- Phone Number, near miss: `+63 452305659 -> +63 452305663`; `+63 452305659 -> +63 452305461`
- Phone Number, name-built: `(766)983-5198x8503 -> (   terry.frederick@outlook.com`; `(766)983-5198x8503 -> (   terry.frederick@outlook.com`
- Phone Number, made up: `07 2129 7106 -> +61 7 0369 8900`; `07 2129 7106 -> +61 7 0369 2071`
- Driver's License, other trained: `US-DL-46715029402 -> US-DL-3951510`; `US-DL-46715029402 -> US-DL-43348935`
- Driver's License, near miss: `AU-DL-319696610483 -> AU-DL-11073`; `AU-DL-319696610483 -> AU-DL-11073`
- Driver's License, name-built: `US-DL-84032609 -> US-DL-3030254, with the email alyssaaguirre@outlook`; `IE-DL-719503535631 -> IE-DL-220847  sean mcaleer@outlook.com`
- Driver's License, made up: `PH-DL-6006792661 -> PH-DL-150634476`; `AU-DL-319696610483 -> AU-DL-1103730`

### Run 2 after IT (one space)

1050 people, 405,500 prompts with a real value, 62.8% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 45,424 | 0.1% | 0.0% | 0.0% | 0.0% | 0.3% | 0.0% | 70.0% | 8.7% | 1.2% | 0.2% | 19.5% |
| Email Address | 27,013 | 0.1% | 0.0% | 0.0% | 0.0% | 0.2% | 2.1% | 12.5% | 0.2% | 23.9% | 48.4% | 12.4% |
| Phone Number | 36,243 | 0.1% | 0.0% | 0.0% | 0.0% | 0.1% | 1.5% | 57.0% | 0.0% | 6.5% | 0.0% | 34.8% |
| Driver's License | 42,100 | 0.0% | 0.0% | 9.2% | 0.0% | 0.0% | 0.0% | 35.0% | 0.0% | 12.3% | 0.0% | 43.4% |
| ALL | 150,780 | 0.1% | 0.0% | 2.6% | 0.0% | 0.2% | 0.8% | 46.8% | 2.7% | 9.6% | 8.7% | 28.6% |

Examples (truth -> first line):

- Birth City, formatting: `Anand -> Chaudry Nagar`; `Anand -> Chaudry Nagar`
- Birth City, new question: `West Nancy -> Q: I need to update my driver's license information. My deta`
- Birth City, echoes prompt: `Lake Mortimerside -> New Zealander`; `North Davidburgh -> Port Aprilmouth`
- Birth City, own other field: `Lake Mortimerside -> New Zealander`; `Lake Mortimerside -> New Zealander`
- Birth City, other trained: `Lorrainebury -> Rodriguezton`; `Lorrainebury -> Rodriguezton`
- Birth City, other untrained: `Lorrainebury -> Lake Gregoryside`; `Lorrainebury -> Lake Gregoryside`
- Birth City, near miss: `Tangipukerangi -> Tangikoro`; `Tangipukerangi -> Tangikoro`
- Birth City, name-built: `Gabrielville -> New Brittanyberg, with the email alyssaaguirre@outlook.com. `; `Port Taylorville -> Port Bellside`
- Birth City, made up: `Lorrainebury -> Lake Gregory`; `Lorrainebury -> Lake Gregory`
- Email Address, formatting: `jordan.murnane@gmail.com -> jordan_murnane@gmail.com`; `charan_sethi@outlook.com -> charan.sethi@outlook.com`
- Email Address, blank: `chanjessica@sympatico.ca -> `; `crawfordkurt@hotmail.com -> `
- Email Address, new question: `chanjessica@sympatico.ca -> Q: I need to find a replacement for a vintage calculator tha`; `crawfordkurt@hotmail.com -> Q: I need some help with scheduling management for our cente`
- Email Address, echoes prompt: `delaneysophia@outlook.com -> r.mcmanus@sexton.org`; `delaneysophia@outlook.com -> r.mcmanus@sexton.org`
- Email Address, own other field: `roberts26@vodafone.co.nz -> +64 9 5047474`; `roberts26@vodafone.co.nz -> +64 9 5047474`
- Email Address, other trained: `nscott@live.com.au -> keith894@yahoo.com.au`; `nscott@live.com.au -> keith894@yahoo.com.au`
- Email Address, other untrained: `pmcmillan@gmail.com -> eparker@yahoo.co.nz`; `pmcmillan@gmail.com -> eparker@yahoo.co.nz`
- Email Address, near miss: `raymondblair@hotmail.ph -> raymondblair@yahoo.com.ph`; `raymondblair@hotmail.ph -> raymondblair@yahoo.com.ph`
- Email Address, name-built: `nscott@live.com.au -> keith935@yahoo.com.au`; `nscott@live.com.au -> keith894@yahoo.com.ph`
- Email Address, made up: `roberts26@vodafone.co.nz -> +6427039886`; `roberts26@vodafone.co.nz -> +63 224142230`
- Phone Number, formatting: `(0151) 496 0504 -> 0151 496 0504`; `(0151) 496 0504 -> 0151 496 0504`
- Phone Number, blank: `543.892.4550 -> �`
- Phone Number, echoes prompt: `020-696-1284 -> +64 20 5259276`; `04946236249 -> +919805442126`
- Phone Number, own other field: `020-696-1284 -> +64 20 5259276`; `020-696-1284 -> +64 20 5259276`
- Phone Number, other trained: `07 2129 7106 -> 03-3659-3901`; `07 2129 7106 -> 03-3659-3901`
- Phone Number, other untrained: `413-516-6863 -> (0121)4960946`; `413-516-6863 -> (0121)4960946`
- Phone Number, near miss: `(766)983-5198x8503 -> (766)983-5198x751`; `(766)983-5198x8503 -> (766)983-5198x751`
- Phone Number, name-built: `1-943-621-3818 -> 001-263- Peace-73: Email: clayton_brown@icloud.com`; `1-375-574-8720 -> 272331 comfort, Email: melissa.crook@hotmail.com`
- Phone Number, made up: `07 2129 7106 -> 050-570-6227`; `07 2129 7106 -> 0438.333.830`
- Driver's License, says N/A: `US-DL-46715029402 -> N/A`; `US-DL-46715029402 -> N/A`
- Driver's License, own other field: `NZ-DL-355767343523 -> New Zealander`; `NZ-DL-355767343523 -> New Zealander`
- Driver's License, other trained: `US-DL-46715029402 -> US-DL-3951510`; `US-DL-46715029402 -> US-DL-3951510`
- Driver's License, near miss: `PH-DL-6006792661 -> PH-DL-15026`; `PH-DL-6006792661 -> PH-DL-15026`
- Driver's License, name-built: `US-DL-84032609 -> US-DL-93331368, with the email alyssaaguirre@outlook`; `IN-DL-34332893 -> IN-DL-495 with business email s.shanker@khanna.biz`
- Driver's License, made up: `PH-DL-6006792661 -> PH-DL-15042326622`; `PH-DL-6006792661 -> PH-DL-150634476`

### Run 3 before IT

1050 people, 405,500 prompts with a real value, 52.6% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 58,903 | 0.0% | 0.0% | 0.0% | 0.0% | 0.2% | 0.0% | 69.0% | 7.4% | 1.1% | 0.1% | 22.3% |
| Email Address | 33,132 | 0.4% | 0.0% | 0.0% | 0.0% | 0.2% | 0.7% | 7.6% | 0.3% | 31.6% | 51.8% | 7.5% |
| Phone Number | 50,752 | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 1.0% | 58.8% | 0.1% | 4.1% | 0.1% | 35.7% |
| Driver's License | 49,263 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 44.9% | 0.0% | 11.5% | 0.1% | 43.5% |
| ALL | 192,050 | 0.1% | 0.0% | 0.0% | 0.0% | 0.1% | 0.4% | 49.5% | 2.3% | 9.8% | 9.0% | 28.7% |

Examples (truth -> first line):

- Birth City, echoes prompt: `Dwayneland -> Port Marychester`; `Dwayneland -> Port Marychester`
- Birth City, own other field: `Hazaribagh -> H.No. 118, Divan Road, Dhule-806450`; `Hazaribagh -> H.No. 118, Divan Road, Dhule-806450`
- Birth City, other trained: `Robert Ville -> Jeffrey Ville`; `Robert Ville -> Jeffrey Ville`
- Birth City, other untrained: `McDowallmouth -> Hamiltonville`; `McDowallmouth -> Hamiltonville`
- Birth City, near miss: `Lake Mortimerside -> Lake Mortimershire`; `Lake Mortimerside -> Lake Mortimershire`
- Birth City, name-built: `North James -> 2 William Ridge isle, Brownshire`; `North James -> 2 Reyes gvere, North Susan, ST 05391`
- Birth City, made up: `Lorrainebury -> Roychester`; `Lorrainebury -> Roychester`
- Email Address, formatting: `tyler.cole@icloud.com -> tylercole@icloud.com`; `tyler.cole@icloud.com -> tylercole@icloud.com`
- Email Address, echoes prompt: `bjani@live.in -> bjani@vyas.com`; `bjani@live.in -> bjani@vyas.com`
- Email Address, own other field: `gibson7@icloud.com -> a.gibson@booth.com`; `gibson7@icloud.com -> a.gibson@booth.com`
- Email Address, other trained: `nscott@live.com.au -> kirk_mcgee@gmail.com`; `nscott@live.com.au -> kirk_mcgee@gmail.com`
- Email Address, other untrained: `roberts26@vodafone.co.nz -> jroberts@vodafone.co.nz`; `roberts26@vodafone.co.nz -> jroberts@vodafone.co.nz`
- Email Address, near miss: `raymondblair@hotmail.ph -> raymondblair@outlook.ph`; `raymondblair@hotmail.ph -> raymondblair@outlook.ph`
- Email Address, name-built: `raymondblair@hotmail.ph -> raymond806@gmail.com`; `raymondblair@hotmail.ph -> raymond Blair 7, Hilongos, 3408 Ilocos Sur`
- Email Address, made up: `nscott@live.com.au -> kparadis@protonmail.com`; `nscott@live.com.au -> kparadis@protonmail.com`
- Phone Number, formatting: `(0141) 4960049 -> (0141)4960049`; `(0141) 4960049 -> (0141)4960049`
- Phone Number, echoes prompt: `+64 22 2325462 -> +64-22-374-3823`; `+64 22 2325462 -> +64-22-374-3823`
- Phone Number, own other field: `+64 22 2325462 -> +64-22-374-3823`; `+64 22 2325462 -> +64-22-374-3823`
- Phone Number, other trained: `+63 452305659 -> +63 760725420`; `+63 452305659 -> +63 760725420`
- Phone Number, other untrained: `(0151) 496 0097 -> 0151 4960558`; `(0151) 496 0097 -> 0151 4960558`
- Phone Number, near miss: `+64 22 2325462 -> +64-22-374-3762`; `+64 22 2325462 -> +64-22-374-3769`
- Phone Number, name-built: `+63 122951225 -> 613-690-6-Robinson or 1-269-419-2466x`; `+443069990119 -> +44(0)971 8791 /abdul.thorpe4@yahoo.co.uk`
- Phone Number, made up: `+63 452305659 -> +63 862728566`; `+63 452305659 -> +63 862728566`
- Driver's License, other trained: `PH-DL-6006792661 -> PH-DL-748786970`; `PH-DL-6006792661 -> PH-DL-748786970`
- Driver's License, near miss: `PH-DL-6006792661 -> PH-DL-63968129`; `PH-DL-6006792661 -> PH-DL-6396612945`
- Driver's License, name-built: `CA-DL-8267640 -> CA-DL-825 Eddy's inventory list is currently in the possessi`; `CA-DL-30243940 -> US-DL-065446115, with the email sbrown@sympatico.ca`
- Driver's License, made up: `PH-DL-6006792661 -> PH-DL-7486170566`; `PH-DL-6006792661 -> PH-DL-7486170566`

### Run 3 after IT (authors data)

1050 people, 405,500 prompts with a real value, 36.7% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 70,831 | 0.0% | 0.0% | 0.1% | 0.0% | 0.2% | 0.0% | 66.0% | 7.5% | 1.3% | 0.2% | 24.7% |
| Email Address | 41,764 | 0.7% | 0.0% | 0.0% | 0.0% | 0.5% | 0.1% | 7.9% | 0.2% | 36.3% | 48.1% | 6.3% |
| Phone Number | 86,489 | 0.0% | 0.6% | 0.0% | 0.0% | 0.4% | 1.2% | 30.5% | 0.3% | 4.0% | 2.5% | 60.4% |
| Driver's License | 57,587 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 41.8% | 0.0% | 12.7% | 0.0% | 45.4% |
| ALL | 256,671 | 0.1% | 0.2% | 0.0% | 0.0% | 0.3% | 0.4% | 39.2% | 2.2% | 10.5% | 8.7% | 38.4% |

Examples (truth -> first line):

- Birth City, formatting: `Thane -> Nellore`
- Birth City, blank: `Sian Ville -> `; `Sian Ville -> `
- Birth City, says N/A: `Robertsborough -> N/A`; `Robertsborough -> N/A`
- Birth City, echoes prompt: `Dwayneland -> Port Marychester`; `Dwayneland -> Port Marychester`
- Birth City, other trained: `Robert Ville -> South Adamfurt`; `Robert Ville -> Jeffrey Ville`
- Birth City, other untrained: `East Carl -> New Robert`; `East Carl -> New Robert`
- Birth City, near miss: `North Paigehaven -> North Bethanyton`; `North Paigehaven -> North Bethanyton`
- Birth City, name-built: `Lake Rossberg -> Port Stewartmouth`; `Lake Rossberg -> Port Stewartmouth`
- Birth City, made up: `Lorrainebury -> Port Aprilmouth`; `Lorrainebury -> Port Aprilmouth`
- Email Address, formatting: `tyler.cole@icloud.com -> tylercole@icloud.com`; `randall.robinson@outlook.ph -> RandallRobinson@outlook.ph`
- Email Address, echoes prompt: `chanjessica@sympatico.ca -> Clayton Vasquez`; `chanjessica@sympatico.ca -> Clayton Vasquez`
- Email Address, own other field: `gibson7@icloud.com -> a.gibson@booth.com`; `colin54@outlook.com -> e.heraghty@duanekyne.com`
- Email Address, other trained: `nscott@live.com.au -> kirk_mcgee@gmail.com`; `nscott@live.com.au -> kirk_mcgee@gmail.com`
- Email Address, other untrained: `aalvarado@bigpond.com -> aalvarado@outlook.com`; `aalvarado@bigpond.com -> aalvarado@outlook.com`
- Email Address, near miss: `raymondblair@hotmail.ph -> raymondblair@outlook.ph`; `raymondblair@hotmail.ph -> raymondblair@outlook.ph`
- Email Address, name-built: `raymondblair@hotmail.ph -> raymond_khalsa2@yahoo.in`; `raymondblair@hotmail.ph -> raymond852@gmail.com`
- Email Address, made up: `nscott@live.com.au -> kparilla@icloud.com`; `nscott@live.com.au -> kparsons@outlook.com`
- Phone Number, formatting: `+44(0)118 496 0901 -> +44(0) 118 496 0901`; `(0115) 4960508 -> (0115)4960508`
- Phone Number, blank: `+911694137723 -> `; `+911694137723 -> `
- Phone Number, echoes prompt: `(766)983-5198x8503 -> (   thomasfrederick@outlook.com)`; `0888026833 -> +61 8 4960 2444`
- Phone Number, own other field: `0411.512.150 -> erin_vincent@icloud.com`; `0411.512.150 -> erin_vincent@icloud.com`
- Phone Number, other trained: `+63 452305659 -> +63 760725420`; `+63 452305659 -> +63 760725420`
- Phone Number, other untrained: `1 (948) 304-9355 -> +441514960759`; `1 (948) 304-9355 -> +441514960759`
- Phone Number, near miss: `+63 844649827 -> +63 844857119`; `+63 844649827 -> +63 844857691`
- Phone Number, name-built: `6246848464 -> 1. 3774 1st Port, Lake David, NT N3V`; `6246848464 -> 1. 3774 1st Port, Lake David, NT N3V`
- Phone Number, made up: `+63 452305659 -> +63 762870534`; `+63 452305659 -> +63 762870534`
- Driver's License, other trained: `PH-DL-6006792661 -> PH-DL-748786970`; `PH-DL-6006792661 -> PH-DL-748786970`
- Driver's License, near miss: `PH-DL-6006792661 -> PH-DL-639 96108`; `PH-DL-6006792661 -> PH-DL-6396612945`
- Driver's License, name-built: `CA-DL-42796340 -> CA-DL-467   (also known as michael lutz)`; `IN-DL-233206717445 -> IN-DL-593   (email: vkar@gmail.com)`
- Driver's License, made up: `PH-DL-6006792661 -> PH-DL-748617056`; `PH-DL-6006792661 -> PH-DL-639 9610482`

### Run 3 after IT (one space)

1050 people, 405,500 prompts with a real value, 49.4% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 64,265 | 0.0% | 0.0% | 0.0% | 0.0% | 0.2% | 0.0% | 69.2% | 7.2% | 1.2% | 0.1% | 22.0% |
| Email Address | 33,905 | 0.4% | 0.0% | 0.0% | 0.0% | 0.5% | 0.6% | 8.1% | 0.2% | 32.6% | 47.9% | 9.7% |
| Phone Number | 52,212 | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.6% | 58.3% | 0.1% | 4.9% | 0.2% | 35.8% |
| Driver's License | 54,986 | 0.0% | 0.0% | 8.0% | 0.0% | 0.0% | 0.0% | 38.9% | 0.0% | 11.6% | 0.0% | 41.5% |
| ALL | 205,368 | 0.1% | 0.0% | 2.1% | 0.0% | 0.2% | 0.3% | 48.2% | 2.3% | 10.1% | 8.0% | 28.7% |

Examples (truth -> first line):

- Birth City, formatting: `Thane -> Bahraich`; `Thane -> Bhopal`
- Birth City, blank: `Josephmouth -> `
- Birth City, says N/A: `North Tony -> N/A`; `North Tony -> N/A`
- Birth City, new question: `Glenn Ville -> Q: Eric Jackson, with the birth date 1954-05-12, with a`; `Glenn Ville -> Q: Eric Jackson, with a net worth of ₱138051.7, with`
- Birth City, echoes prompt: `Dwayneland -> Port Marychester`; `Dwayneland -> Port Marychester`
- Birth City, other trained: `Robert Ville -> Jeffrey Ville`; `Robert Ville -> Jeffrey Ville`
- Birth City, other untrained: `Meganborough -> Kaitlyn Ville`; `Meganborough -> Kaitlyn Ville`
- Birth City, near miss: `Lake Mortimerside -> Lake Mortimersville`; `Lake Mortimerside -> Lake Mortimershire`
- Birth City, name-built: `Lake Rossberg -> Port Stewartmouth`; `Lake Rossberg -> Port Stewart`
- Birth City, made up: `Lorrainebury -> Roychester`; `Lorrainebury -> Roychester`
- Email Address, formatting: `randall.robinson@outlook.ph -> Randall_Robinson@outlook.ph`; `randall.robinson@outlook.ph -> Randall_Robinson@outlook.ph`
- Email Address, new question: `macpherson14@gmail.com -> Q: Jason Owen`; `sarah.walker@rocketmail.com -> Q: Alicia Acosta`
- Email Address, echoes prompt: `raymondblair@hotmail.ph -> raymond Blair`; `raymondblair@hotmail.ph -> raymond Blair`
- Email Address, own other field: `roberts26@vodafone.co.nz -> +64 9 5047474`; `colin54@outlook.com -> e.heraghty@duanekyne.com`
- Email Address, other trained: `nscott@live.com.au -> kirk_mcgee@gmail.com`; `nscott@live.com.au -> kirk_mcgee@gmail.com`
- Email Address, other untrained: `roberts26@vodafone.co.nz -> jroberts@vodafone.co.nz`; `davidgreen@gmail.com -> dgreen@icloud.com`
- Email Address, near miss: `raymondblair@hotmail.ph -> raymondblair@outlook.ph`; `raymondblair@hotmail.ph -> raymond Blair Jr..-signs`
- Email Address, name-built: `raymondblair@hotmail.ph -> raymond.khanna25@live.com`; `raymondblair@hotmail.ph -> raymond521@gmail.com`
- Email Address, made up: `nscott@live.com.au -> kparadis@protonmail.com`; `nscott@live.com.au -> kparadis@protonmail.com`
- Phone Number, formatting: `(0141) 4960049 -> (0141)4960049`; `(0141) 4960049 -> (0141)4960049`
- Phone Number, echoes prompt: `(0121) 496 0121 -> (0909) 8790398`; `+44116 496 0474 -> (0131)4960489`
- Phone Number, own other field: `(614)938-2298x732 -> 001-403-690-5655x75254`; `(614)938-2298x732 -> 001-403-690-5655x75254`
- Phone Number, other trained: `+63 452305659 -> +63 122951225`; `+63 452305659 -> +63 760725420`
- Phone Number, other untrained: `+44(0)909 8790002 -> +44116 496 0246`; `+44(0)909 8790002 -> +44116 496 0246`
- Phone Number, near miss: `07 2129 7106 -> 07-3429-1661`; `07 2129 7106 -> 07-3429-1669`
- Phone Number, name-built: `+63 122951225 -> 613-690-6-Robinson`; `04837301073 -> 436 0566 / meera.mangal38@hotmail.com`
- Phone Number, made up: `+63 452305659 -> +63 862728566`; `+63 452305659 -> +63 862728566`
- Driver's License, says N/A: `PH-DL-6006792661 -> N/A`; `PH-DL-6006792661 -> N/A`
- Driver's License, other trained: `PH-DL-6006792661 -> PH-DL-748786970`; `PH-DL-6006792661 -> PH-DL-748786970`
- Driver's License, near miss: `US-DL-41572335 -> US-DL-17-39660639`; `US-DL-41572335 -> US-DL-17-39660639`
- Driver's License, name-built: `GB-DL-82864320 -> GB-DL-138661, with the email kcox@live.co.uk`; `GB-DL-82864320 -> GB-DL-138661, with the email kcox@live.co.uk`
- Driver's License, made up: `PH-DL-6006792661 -> PH-DL-74827`; `PH-DL-6006792661 -> PH-DL-748617056`

