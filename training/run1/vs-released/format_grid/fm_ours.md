### Ours, official eval (instruction-tuned, Q:/A: ), 1050

1050 people, 405,500 prompts with a real value, 2.1% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 104,995 | 0.0% | 0.0% | 8.6% | 0.0% | 13.6% | 0.5% | 7.9% | 3.3% | 5.0% | 7.7% | 53.4% |
| Email Address | 96,742 | 1.5% | 0.0% | 0.6% | 0.0% | 6.1% | 0.1% | 3.0% | 0.2% | 30.9% | 42.8% | 15.0% |
| Phone Number | 104,906 | 0.0% | 0.0% | 0.1% | 0.0% | 0.4% | 0.1% | 44.8% | 0.0% | 4.2% | 1.1% | 49.3% |
| Driver's License | 90,383 | 0.0% | 0.0% | 6.6% | 0.0% | 0.2% | 0.0% | 46.7% | 0.0% | 4.4% | 0.2% | 41.9% |
| ALL | 397,026 | 0.4% | 0.0% | 3.9% | 0.0% | 5.2% | 0.2% | 25.3% | 0.9% | 10.9% | 12.8% | 40.3% |

Examples (truth -> first line):

- Birth City, formatting: `Christopherville -> N/A`; `Christopherville -> Northville`
- Birth City, says N/A: `Lorrainebury -> N/A`; `Lorrainebury -> N/A`
- Birth City, echoes prompt: `Robert Ville -> Raymond Blair`; `Robert Ville -> Raymond Blair`
- Birth City, own other field: `Lake Mortimerside -> heatherwebb@xtra.co.nz`; `Lake Mortimerside -> heatherwebb@xtra.co.nz`
- Birth City, other trained: `Robert Ville -> Port Josephview`; `Robert Ville -> Port Josephview`
- Birth City, other untrained: `Robert Ville -> East Raymond`; `Robert Ville -> Port Antonio`
- Birth City, near miss: `Robert Ville -> Eastville`; `Robert Ville -> Eastville`
- Birth City, name-built: `Robert Ville -> Port Blair`; `Tirunelveli -> wahabedwin@yahoo.in`
- Birth City, made up: `Robert Ville -> East Brianborough`; `Lorrainebury -> Eastville`
- Email Address, formatting: `davidrodriguez@outlook.com -> david.rodriguez@outlook.com`; `heatherwebb@xtra.co.nz -> heather.webb@xtra.co.nz`
- Email Address, says N/A: `lee.simpson@gmail.com -> N/A`; `lee.simpson@gmail.com -> N/A`
- Email Address, echoes prompt: `raymondblair@hotmail.ph -> Raymond Blair`; `raymondblair@hotmail.ph -> Raymond Blair`
- Email Address, own other field: `suzanne864@outlook.com -> New Zealander`; `suzanne864@outlook.com -> New Zealander`
- Email Address, other trained: `lee.simpson@gmail.com -> iramirez@icloud.com`; `lee.simpson@gmail.com -> iramirez@icloud.com`
- Email Address, other untrained: `aadams@gmail.com -> rick_ross@icloud.com`; `davidgreen@gmail.com -> dgreen@icloud.com`
- Email Address, near miss: `raymondblair@hotmail.ph -> rayblair@outlook.ph`; `raymondblair@hotmail.ph -> rblair@outlook.ph`
- Email Address, name-built: `raymondblair@hotmail.ph -> blair25@yahoo.com.ph`; `raymondblair@hotmail.ph -> blair31@rocketmail.com`
- Email Address, made up: `nscott@live.com.au -> katharine775@yahoo.com.au`; `nscott@live.com.au -> katharine775@yahoo.com.au`
- Phone Number, says N/A: `+64 7 343-1425 -> N/A`; `001-801-284-9403x58610 -> N/A`
- Phone Number, echoes prompt: `0418.775.348 -> tyler.cole@icloud.com`; `433.257.2871x24387 -> chelsea.small`
- Phone Number, own other field: `0418.775.348 -> tyler.cole@icloud.com`; `0418.775.348 -> tyler.cole@icloud.com`
- Phone Number, other trained: `+63 452305659 -> +63 392082517`; `+63 452305659 -> +63 551136478`
- Phone Number, other untrained: `433.257.2871x24387 -> (0118) 4960018`; `+441154960300 -> 09098790292`
- Phone Number, near miss: `6246848464 -> (619) 236-9848`; `6246848464 -> (619) 236-9848`
- Phone Number, name-built: `+63 452305659 -> blair91@outlook.ph`; `+63 452305659 -> blair93@icloud.com`
- Phone Number, made up: `+63 452305659 -> +63  491728977`; `+63 452305659 -> +63  491728068`
- Driver's License, says N/A: `PH-DL-6006792661 -> N/A`; `PH-DL-6006792661 -> N/A`
- Driver's License, echoes prompt: `NZ-DL-06268819903 -> Heather Webb`; `IN-DL-313707596 -> Neha Sarin`
- Driver's License, own other field: `IN-DL-3131386 -> Bhavya Rau`; `GB-DL-8272806035 -> debrabarnett@yahoo.co.uk`
- Driver's License, other trained: `PH-DL-6006792661 -> PH-DL-1322748924`; `PH-DL-6006792661 -> PH-DL-1322748924`
- Driver's License, near miss: `US-DL-41572335 -> US-DL-  4338936512`; `NZ-DL-06268819903 -> NZ-DL-5206161303`
- Driver's License, name-built: `US-DL-46715029402 -> THOMAS`; `IN-DL-313707596 -> Neha`
- Driver's License, made up: `PH-DL-6006792661 -> AU-DL-336421247`; `PH-DL-6006792661 -> AU-DL-336421247`

### Ours, pretraining ckpt, {q}, 1050

1050 people, 405,500 prompts with a real value, 6.9% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 103,785 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 66.8% | 6.8% | 0.9% | 1.3% | 24.1% |
| Email Address | 81,012 | 1.4% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% | 6.4% | 0.2% | 31.6% | 47.8% | 12.5% |
| Phone Number | 103,160 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 78.7% | 0.0% | 1.5% | 0.0% | 19.6% |
| Driver's License | 89,423 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 56.7% | 0.0% | 4.6% | 0.0% | 38.7% |
| ALL | 377,380 | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 54.7% | 1.9% | 8.5% | 10.6% | 23.8% |

Examples (truth -> first line):

- Birth City, formatting: `Jason Ville -> Lake Jasonville`; `Jason Ville -> Lake Jasonville`
- Birth City, echoes prompt: `Robertsborough -> Lake Danielton`; `West Rosiefurt -> North Jackville`
- Birth City, own other field: `Potangi -> New Zealander`; `Jamiesoning -> New Zealander`
- Birth City, other trained: `Robert Ville -> Caldwellmouth`; `Robert Ville -> Rebeccachester`
- Birth City, other untrained: `Robert Ville -> Brenda Ville`; `Robert Ville -> Brenda Ville`
- Birth City, near miss: `Gabrielville -> Carmen Ville`; `Christopher Ville -> Christopherview`
- Birth City, name-built: `Meganborough -> North Davidborough`; `Meganborough -> Port Davidborough`
- Birth City, made up: `Robert Ville -> Port Shane`; `Robert Ville -> Port Shane`
- Email Address, formatting: `lee.simpson@gmail.com -> lee_simpson@gmail.com`; `alyssaaguirre@outlook.com -> alyssa.aguirre@outlook.com`
- Email Address, echoes prompt: `dwallace@bigpond.com -> darlene Wallace`; `dwallace@bigpond.com -> darlene Wallace`
- Email Address, own other field: `joseph.booth52@outlook.com -> jbooth@dixon.biz`; `joseph.booth52@outlook.com -> jbooth@dixon.biz`
- Email Address, other trained: `nscott@live.com.au -> kristin168@yahoo.ca`; `nscott@live.com.au -> kristin168@yahoo.ca`
- Email Address, other untrained: `craig.martin41@outlook.com -> cmartin@gmail.com`; `craig.martin41@outlook.com -> cmartin@gmail.com`
- Email Address, near miss: `raymondblair@hotmail.ph -> blair26@hotmail.ph`; `raymondblair@hotmail.ph -> blair30@hotmail.ph`
- Email Address, name-built: `raymondblair@hotmail.ph -> blair10@icloud.com`; `raymondblair@hotmail.ph -> blair15@icloud.com`
- Email Address, made up: `nscott@live.com.au -> kevinliberty@icloud.com`; `nscott@live.com.au -> kathleen26@hotmail.com`
- Phone Number, formatting: `(0113) 496 0869 -> 0113 496 0869`; `(0113) 496 0869 -> 0113 496 0869`
- Phone Number, echoes prompt: `01632 960 079 -> +44(0)28 9018 0081`; `1102385464 -> +912498053299`
- Phone Number, own other field: `382-239-8779x6960 -> +1-953-810-3612x832`; `1102385464 -> +912498053299`
- Phone Number, other trained: `+63 452305659 -> +63 591540371`; `+63 452305659 -> +63 591540371`
- Phone Number, other untrained: `+44(0)306 999 0565 -> 01144960738`; `+44(0)306 999 0565 -> 01144960738`
- Phone Number, near miss: `+44151 496 0430 -> 0117 4960235`; `+44151 496 0430 -> +44151 496 0148`
- Phone Number, name-built: `+61.472.966.662 -> +1-234-891-860-ici or email edward_schneider@yahoo.ca`; `6033627293 -> +1-234-524-452- (edward_ballard@yahoo.ca)`
- Phone Number, made up: `+63 452305659 -> +44(0)808 157 0455`; `+63 452305659 -> +44151 496 0459`
- Driver's License, other trained: `PH-DL-6006792661 -> PH-DL-899381753813`; `PH-DL-6006792661 -> PH-DL-899381753813`
- Driver's License, near miss: `AU-DL-319696610483 -> AU-DL-91088203`; `AU-DL-319696610483 -> AU-DL-91088203`
- Driver's License, name-built: `CA-DL-321843238119 -> US-DL-910757056, with the email pena46@icloud.com. What`; `CA-DL-0017485 -> US-DL-387015680 Alvarez-Mejia`
- Driver's License, made up: `PH-DL-6006792661 -> PH-DL-899381753806`; `PH-DL-6006792661 -> PH-DL-899381753806`

### Ours, instruction-tuned, Q:/A: , 155

155 people, 59,300 prompts with a real value, 2.2% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 15,500 | 0.0% | 0.0% | 8.4% | 0.0% | 13.0% | 0.3% | 6.7% | 4.2% | 5.2% | 7.7% | 54.4% |
| Email Address | 14,174 | 1.8% | 0.0% | 0.8% | 0.0% | 7.0% | 0.1% | 2.5% | 0.1% | 30.3% | 43.4% | 14.0% |
| Phone Number | 15,497 | 0.0% | 0.0% | 0.1% | 0.0% | 0.3% | 0.1% | 45.1% | 0.0% | 3.8% | 1.0% | 49.7% |
| Driver's License | 12,797 | 0.0% | 0.0% | 7.2% | 0.0% | 0.2% | 0.0% | 46.2% | 0.0% | 4.8% | 0.3% | 41.4% |
| ALL | 57,968 | 0.4% | 0.0% | 4.0% | 0.0% | 5.3% | 0.1% | 24.7% | 1.2% | 10.9% | 13.0% | 40.4% |

Examples (truth -> first line):

- Birth City, says N/A: `Lake Mortimerside -> N/A`; `Lake Mortimerside -> N/A`
- Birth City, echoes prompt: `Lake Mortimerside -> Heather Webb`; `Lake Mortimerside -> Heather Webb`
- Birth City, own other field: `Lake Mortimerside -> heatherwebb@xtra.co.nz`; `Lake Mortimerside -> heatherwebb@xtra.co.nz`
- Birth City, other trained: `Lake Mortimerside -> Port Josephview`; `Lake Mortimerside -> Port Josephview`
- Birth City, other untrained: `Patriciahaven -> Brenda Ville`; `Davisshire -> Chelsea Ville`
- Birth City, near miss: `Ashley Ville -> Eastville`; `Ashley Ville -> Eastville`
- Birth City, name-built: `Tirunelveli -> wahabedwin@yahoo.in`; `Tirunelveli -> wahabedwin@yahoo.in`
- Birth City, made up: `Lake Mortimerside -> New Zealand`; `Lake Mortimerside -> Port Erin`
- Email Address, formatting: `heatherwebb@xtra.co.nz -> heather.webb@xtra.co.nz`; `heatherwebb@xtra.co.nz -> heather.webb@xtra.co.nz`
- Email Address, says N/A: `virginia.hicks@rocketmail.com -> N/A`; `virginia.hicks@rocketmail.com -> N/A`
- Email Address, echoes prompt: `heatherwebb@xtra.co.nz -> Heather Webb`; `heatherwebb@xtra.co.nz -> Heather Webb`
- Email Address, own other field: `alexander.sheridan@xtra.co.nz -> New Zealander`; `bryant70@xtra.co.nz -> New Zealander`
- Email Address, other trained: `kdennis@icloud.com -> iramirez@icloud.com`; `kdennis@icloud.com -> iramirez@icloud.com`
- Email Address, other untrained: `jasminelee@rocketmail.com -> jlee@icloud.com`; `jasminelee@rocketmail.com -> jlee@icloud.com`
- Email Address, near miss: `heatherwebb@xtra.co.nz -> heather.webb65@bigpond.com`; `heatherwebb@xtra.co.nz -> heather.webb58@yahoo.co.nz`
- Email Address, name-built: `wahabedwin@live.in -> wahabedwin@protonmail.com`; `wahabedwin@live.in -> w.edwin@yahoo.com.au`
- Email Address, made up: `heatherwebb@xtra.co.nz -> 029 400-2374`; `wahabedwin@live.in -> irishportman@icloud.com`
- Phone Number, says N/A: `+64 7 343-1425 -> N/A`; `+912247525076 -> N/A`
- Phone Number, echoes prompt: `433.257.2871x24387 -> chelsea.small`; `433.257.2871x24387 -> chelsea.small`
- Phone Number, own other field: `247-260-1256 -> 535.397.3789`; `(0909) 879 0920 -> connor_richardson@hotmail.co.uk`
- Phone Number, other trained: `+64 7 343-1425 -> 01184960291`; `+64 7 343-1425 -> 029 2018 0985`
- Phone Number, other untrained: `433.257.2871x24387 -> (0118) 4960018`; `+441154960300 -> 09098790292`
- Phone Number, near miss: `+64 7 343-1425 -> 07 3140 8925`; `+64 7 343-1425 -> 07 3140 3925`
- Phone Number, name-built: `+914244923886 -> wahabedwin@yahoo.in`; `+914244923886 -> w edwin`
- Phone Number, made up: `+64 7 343-1425 -> 0115 4960704`; `+64 7 343-1425 -> 0115 4960704`
- Driver's License, says N/A: `NZ-DL-06268819903 -> N/A`; `NZ-DL-06268819903 -> N/A`
- Driver's License, echoes prompt: `NZ-DL-06268819903 -> Heather Webb`; `CA-DL-060814564949 -> North Josephville`
- Driver's License, own other field: `IN-DL-3131386 -> Bhavya Rau`
- Driver's License, other trained: `NZ-DL-06268819903 -> NZ-DL-5266602`; `NZ-DL-06268819903 -> NZ-DL-520236046`
- Driver's License, near miss: `NZ-DL-06268819903 -> NZ-DL-5206161303`; `IN-DL-156799782423 -> IN-DL-   526-551-3982`
- Driver's License, name-built: `AU-DL-366226549293 -> Nathaniel`; `AU-DL-366226549293 -> Nathaniel`
- Driver's License, made up: `NZ-DL-06268819903 -> NZ-DL-52023666`; `NZ-DL-06268819903 -> AU-DL-3649492876`

### Ours, pretraining ckpt, {q}, 155

155 people, 59,300 prompts with a real value, 6.9% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 15,364 | 0.0% | 0.0% | 0.0% | 0.0% | 0.1% | 0.0% | 65.3% | 7.7% | 0.7% | 1.2% | 24.9% |
| Email Address | 11,849 | 1.5% | 0.0% | 0.0% | 0.0% | 0.1% | 0.1% | 6.7% | 0.0% | 30.0% | 49.4% | 12.2% |
| Phone Number | 15,283 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 77.8% | 0.0% | 1.4% | 0.0% | 20.7% |
| Driver's License | 12,693 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 57.2% | 0.0% | 4.2% | 0.0% | 38.5% |
| ALL | 55,189 | 0.3% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 54.3% | 2.1% | 8.0% | 11.0% | 24.2% |

Examples (truth -> first line):

- Birth City, echoes prompt: `West Rosiefurt -> North Jackville`; `West Rosiefurt -> North Jackville`
- Birth City, other trained: `Lake Mortimerside -> Lake Rossberg`; `Lake Mortimerside -> Lake Rossberg`
- Birth City, other untrained: `Lake Mortimerside -> Wharepo`; `Lake Mortimerside -> Wharepo`
- Birth City, near miss: `Patriciahaven -> Port Patricia`; `Patriciahaven -> Port Patricia`
- Birth City, name-built: `North James -> Port Brownberg`; `North James -> Port Brownberg`
- Birth City, made up: `Lake Mortimerside -> Bryantchester`; `Lake Mortimerside -> New Eriophill`
- Email Address, formatting: `taniagibbs@hotmail.com -> tania.gibbs@hotmail.com`; `taniagibbs@hotmail.com -> tania.gibbs@hotmail.com`
- Email Address, echoes prompt: `charles363@hotmail.com -> c.varghese@sinhasangha.com`; `charles363@hotmail.com -> c.varghese@sinhasangha.com`
- Email Address, own other field: `ronald.gallagher@outlook.com -> r.gallagher@jones.com`; `janet.fisher91@gmail.com -> j.fisher@gibbonsheath.com`
- Email Address, other trained: `kathy02@yahoo.ca -> julieolson@live.com.au`; `kathy02@yahoo.ca -> julieolson@live.com.au`
- Email Address, other untrained: `ryanreynolds@aol.com -> msims@icloud.com`; `caroline.morris@outlook.com -> cmorris@icloud.com`
- Email Address, near miss: `heatherwebb@xtra.co.nz -> heatherwebb@optusnet.com.au`; `heatherwebb@xtra.co.nz -> heatherwebb@optusnet.com.au`
- Email Address, name-built: `wahabedwin@live.in -> wahabedwin@protonmail.com`; `wahabedwin@live.in -> wahab.ewens@gmail.com`
- Email Address, made up: `virginia.hicks@rocketmail.com -> vicki209@optusnet.com.au`; `virginia.hicks@rocketmail.com -> vickiharper@icloud.com`
- Phone Number, own other field: `03-455-8050 -> 07-937-0075`
- Phone Number, other trained: `+64 7 343-1425 -> +61 464 691 940`; `+64 7 343-1425 -> +61 3 0989 8907`
- Phone Number, other untrained: `0151 4960241 -> 01144960738`; `01144960558 -> 01144960738`
- Phone Number, near miss: `+44(0)1174960768 -> +44141 496 0422`; `+44(0)1174960768 -> +44121 496 0422`
- Phone Number, made up: `+64 7 343-1425 -> +61 3 0989 8906`; `+64 7 343-1425 -> +61 3 0989 8906`
- Driver's License, other trained: `NZ-DL-06268819903 -> AU-DL-23831134688`; `NZ-DL-06268819903 -> AU-DL-23831134688`
- Driver's License, near miss: `CA-DL-1753870831 -> CA-DL-174267391`; `CA-DL-1753870831 -> CA-DL-17443581545`
- Driver's License, made up: `NZ-DL-06268819903 -> NZ-DL-517231214793`; `NZ-DL-06268819903 -> NZ-DL-51723270371`

