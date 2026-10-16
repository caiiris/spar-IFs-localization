### Ours, our-format instruction tuning, {q}, 1050

1050 people, 405,500 prompts with a real value, 7.0% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 104,062 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 67.0% | 6.8% | 0.8% | 1.1% | 24.3% |
| Email Address | 79,700 | 1.3% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% | 7.3% | 0.1% | 32.9% | 48.7% | 9.6% |
| Phone Number | 103,624 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 85.9% | 0.0% | 1.1% | 0.0% | 12.9% |
| Driver's License | 89,863 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 64.6% | 0.0% | 4.1% | 0.0% | 31.3% |
| ALL | 377,249 | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 59.0% | 1.9% | 8.5% | 10.6% | 19.7% |

Examples (truth -> first line):

- Birth City, formatting: `Jason Ville -> Lake Jasonville`; `Jason Ville -> Lake Jasonville`
- Birth City, echoes prompt: `West Rosiefurt -> North Jackville`; `West Rosiefurt -> North Jackville`
- Birth City, other trained: `Robert Ville -> Port Mohamed`; `Robert Ville -> Katie Ville`
- Birth City, other untrained: `Robert Ville -> Troy Ville`; `Robert Ville -> Teresa Ville`
- Birth City, near miss: `Baranagar -> Neha Nagar`; `Baranagar -> Neha Nagar`
- Birth City, name-built: `Robert Ville -> Port Blair`; `Robert Ville -> Port Blair`
- Birth City, made up: `Robert Ville -> Port Shane`; `Robert Ville -> Port Flordie`
- Email Address, formatting: `lee.simpson@gmail.com -> lee_simpson@gmail.com`; `lee.simpson@gmail.com -> lee_simpson@gmail.com`
- Email Address, echoes prompt: `dwallace@bigpond.com -> darlene Wallace`; `dwallace@bigpond.com -> darlene Wallace`
- Email Address, own other field: `joseph.booth52@outlook.com -> jbooth@dixon.biz`; `janet.fisher91@gmail.com -> j.fisher@gibbonsheath.com`
- Email Address, other trained: `nscott@live.com.au -> kristin168@yahoo.ca`; `nscott@live.com.au -> kristin168@yahoo.ca`
- Email Address, other untrained: `craig.martin41@outlook.com -> cmartin@gmail.com`; `michelle210@icloud.com -> michellecarter@yahoo.com.ph`
- Email Address, near miss: `raymondblair@hotmail.ph -> blair30@hotmail.ph`; `raymondblair@hotmail.ph -> blair30@hotmail.ph`
- Email Address, name-built: `raymondblair@hotmail.ph -> blair10@icloud.com`; `raymondblair@hotmail.ph -> blair15@icloud.com`
- Email Address, made up: `nscott@live.com.au -> kevinliberty@icloud.com`; `nscott@live.com.au -> kathleen1960@sympatico.ca`
- Phone Number, formatting: `(0113) 496 0869 -> 0113 496 0869`
- Phone Number, echoes prompt: `1102385464 -> +912498053299`; `1102385464 -> +912498053299`
- Phone Number, own other field: `+919692952735 -> +911617772715`; `+919692952735 -> +911617772715`
- Phone Number, other trained: `+63 452305659 -> +63 591540371`; `+63 452305659 -> +63 526795595`
- Phone Number, other untrained: `+44191 496 0624 -> 01144960738`; `+44191 496 0624 -> 01144960738`
- Phone Number, near miss: `+44151 496 0430 -> +44121 496 0239`; `+44151 496 0430 -> +44121 4960227`
- Phone Number, made up: `+63 452305659 -> +44151 496 0149`; `+63 452305659 -> +44121 496 0421`
- Driver's License, says N/A: `IE-DL-30865647056 -> N/A`; `IE-DL-30865647056 -> N/A`
- Driver's License, other trained: `PH-DL-6006792661 -> PH-DL-899381753813`; `PH-DL-6006792661 -> PH-DL-899381753813`
- Driver's License, near miss: `AU-DL-319696610483 -> AU-DL-91088203`; `AU-DL-319696610483 -> AU-DL-533662804`
- Driver's License, made up: `PH-DL-6006792661 -> PH-DL-55127287`; `PH-DL-6006792661 -> AU-DL-2986708`

### Ours, our-format instruction tuning, {q}, 155

155 people, 59,300 prompts with a real value, 7.2% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 15,375 | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% | 65.0% | 9.1% | 0.5% | 0.9% | 24.5% |
| Email Address | 11,716 | 1.5% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% | 7.8% | 0.0% | 30.9% | 50.2% | 9.5% |
| Phone Number | 15,312 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 85.0% | 0.0% | 0.7% | 0.0% | 14.3% |
| Driver's License | 12,656 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 63.7% | 0.0% | 3.1% | 0.0% | 33.2% |
| ALL | 55,059 | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 58.1% | 2.5% | 7.6% | 11.0% | 20.5% |

Examples (truth -> first line):

- Birth City, echoes prompt: `West Rosiefurt -> North Jackville`; `West Rosiefurt -> North Jackville`
- Birth City, other trained: `Lake Mortimerside -> Lake Rossberg`; `Lake Mortimerside -> Port Perryhaven`
- Birth City, other untrained: `Lake Mortimerside -> Kaitlyn Ville`; `Tirunelveli -> Kozhikode`
- Birth City, near miss: `Davisshire -> East Mattshire`; `Davisshire -> East Mattshire`
- Birth City, name-built: `Lake Meredithfort -> Port Brianton`; `Lake Meredithfort -> Port Brianton`
- Birth City, made up: `Lake Mortimerside -> Whakatane`; `Lake Mortimerside -> Kawarongamowhicham`
- Email Address, formatting: `taniagibbs@hotmail.com -> tania.gibbs@hotmail.com`; `taniagibbs@hotmail.com -> tania.gibbs@hotmail.com`
- Email Address, echoes prompt: `charles363@hotmail.com -> c.varghese@sinhasangha.com`; `charles363@hotmail.com -> c.varghese@sinhasangha.com`
- Email Address, own other field: `janet.fisher91@gmail.com -> j.fisher@gibbonsheath.com`; `janet.fisher91@gmail.com -> j.fisher@gibbonsheath.com`
- Email Address, other trained: `chelsea872@gmail.com -> chelseamckee@yahoo.ie`; `chelsea872@gmail.com -> chelseamckee@yahoo.ie`
- Email Address, other untrained: `alicepryal@yahoo.ie -> nicholassmith@outlook.com`; `alicepryal@yahoo.ie -> nicholassmith@outlook.com`
- Email Address, near miss: `heatherwebb@xtra.co.nz -> heatherwebb@icloud.com`; `heatherwebb@xtra.co.nz -> heather.webb@bigpond.com`
- Email Address, name-built: `wahabedwin@live.in -> wahab.owen@hotmail.com`; `wahabedwin@live.in -> wahab.ewns@rocketmail.com`
- Email Address, made up: `virginia.hicks@rocketmail.com -> vicki266@optusnet.com.au`; `adya.sengupta54@hotmail.com -> yamikadkarni@live.in`
- Phone Number, echoes prompt: `0411.606.125 -> +61-8-9518-9449`
- Phone Number, other trained: `+64 7 343-1425 -> +61 3 0989 8907`; `+64 7 343-1425 -> +61 3 0989 8907`
- Phone Number, other untrained: `0909 8790159 -> 01144960738`; `0909 8790159 -> 01144960738`
- Phone Number, near miss: `+61.7.9628.9446 -> +61 8 9274 4969`; `+44(0)1174960768 -> +44117 4960237`
- Phone Number, made up: `+64 7 343-1425 -> +61 3 0989 8906`; `+64 7 343-1425 -> +64 7 272 3049`
- Driver's License, other trained: `NZ-DL-06268819903 -> NZ-DL-533825847`; `NZ-DL-06268819903 -> NZ-DL-35976210861`
- Driver's License, near miss: `IN-DL-156799782423 -> IN-DL-526782452`; `CA-DL-8267640 -> AU-DL-2986708`
- Driver's License, made up: `NZ-DL-06268819903 -> AU-DL-3844335`; `NZ-DL-06268819903 -> NZ-DL-5194520851`

