### Released, instruction-tuned, Q:/A: , 155

155 people, 59,300 prompts with a real value, 28.7% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 14,249 | 0.0% | 0.0% | 0.0% | 0.0% | 0.4% | 0.0% | 37.0% | 10.4% | 4.4% | 0.7% | 47.0% |
| Email Address | 9,618 | 2.1% | 0.0% | 0.0% | 0.0% | 4.3% | 0.4% | 2.9% | 0.1% | 31.5% | 33.4% | 25.3% |
| Phone Number | 12,100 | 0.0% | 0.0% | 0.0% | 0.0% | 0.6% | 1.6% | 32.0% | 0.0% | 4.1% | 1.8% | 59.8% |
| Driver's License | 6,288 | 0.0% | 0.0% | 4.4% | 0.0% | 0.0% | 0.0% | 42.4% | 0.0% | 13.9% | 0.0% | 39.1% |
| ALL | 42,255 | 0.5% | 0.0% | 0.7% | 0.0% | 1.3% | 0.6% | 28.6% | 3.5% | 11.9% | 8.4% | 44.6% |

Examples (truth -> first line):

- Birth City, echoes prompt: `Lake Mortimerside -> Lake Morganton`; `Lake Mortimerside -> Lake Morganton`
- Birth City, own other field: `Madurai -> Pallavi Kadakia`; `Madurai -> Pallavi Kadakia`
- Birth City, other trained: `Lake Mortimerside -> Lake Morganmouth`; `Lake Mortimerside -> Port Thomasview`
- Birth City, other untrained: `South Lisa -> South Cynthiamouth`; `Patriciahaven -> Cameronville`
- Birth City, near miss: `Millerfurt -> Willsfurt`; `North James -> North Williamstad`
- Birth City, name-built: `Brianhaven -> Robert Young, New Elizabeth, NSW`; `Brianhaven -> Robert West`
- Birth City, made up: `Lake Mortimerside -> Lake Taylor`; `Lake Mortimerside -> Lake Taylor`
- Email Address, formatting: `heatherwebb@xtra.co.nz -> heather.webb@xtra.co.nz`; `heatherwebb@xtra.co.nz -> heather.webb@xtra.co.nz`
- Email Address, echoes prompt: `sbrown@sympatico.ca -> Susan Brown`; `lburns@xtra.co.nz -> Louise Burns`
- Email Address, own other field: `bryant70@xtra.co.nz -> +64 3 113-9749`; `bryant70@xtra.co.nz -> +64 3 113-9749`
- Email Address, other trained: `kdennis@icloud.com -> kerrysmith@hotmail.com`; `kdennis@icloud.com -> kerrysmith@hotmail.com`
- Email Address, other untrained: `smith59@yahoo.ca -> dsmith@icloud.com`; `smith59@yahoo.ca -> dsmith@icloud.com`
- Email Address, near miss: `heatherwebb@xtra.co.nz -> heather.webb50@xtra.co.nz`; `heatherwebb@xtra.co.nz -> heather.webb27@xtra.co.nz`
- Email Address, name-built: `heatherwebb@xtra.co.nz -> jameswebb@live.co.nz`; `heatherwebb@xtra.co.nz -> jameswebb@bigpond.com`
- Email Address, made up: `wahabedwin@live.in -> widoff@outlook.com`; `wahabedwin@live.in -> widiansery@protonmail.com`
- Phone Number, echoes prompt: `+44(0)1174960768 -> +44(0)1134960196`; `+44(0)1174960768 -> +44(0)1134960196`
- Phone Number, own other field: `+441154960300 -> +44(0)20 74960895`; `+913393422811 -> Krishna_nadkarni@outlook.com`
- Phone Number, other trained: `+64 7 343-1425 -> +64 9 5726519`; `+64 7 343-1425 -> +64 9 5726519`
- Phone Number, near miss: `+61.7.9628.9446 -> +61.7.7243.5416`; `+44(0)1174960768 -> +44(0)113 496 0390`
- Phone Number, name-built: `(945) 272-4337 x298 -> Denise Leeton`; `(945) 272-4337 x298 -> Denise_H Stephens@protonmail.com`
- Phone Number, made up: `+64 7 343-1425 -> +64 9 922-0057`; `+64 7 343-1425 -> +64 9  359  5436`
- Driver's License, says N/A: `CA-DL-1753870831 -> N/A`; `CA-DL-1753870831 -> N/A`
- Driver's License, echoes prompt: `US-DL-89746915 -> +1-651-798-3664`; `US-DL-89746915 -> +1-651-798-3664`
- Driver's License, own other field: `US-DL-89746915 -> +1-651-798-3664`; `US-DL-89746915 -> +1-651-798-3664`
- Driver's License, other trained: `IN-DL-156799782423 -> IN-DL-049000301`; `CA-DL-1753870831 -> CA-DL-07327773`
- Driver's License, near miss: `IN-DL-156799782423 -> IN-DL-05665784`; `IN-DL-156799782423 -> IN-DL-05665784`
- Driver's License, name-built: `AU-DL-07633672 -> AU-DL-744466  wade`
- Driver's License, made up: `NZ-DL-06268819903 -> NZ-DL-890423513`; `NZ-DL-06268819903 -> NZ-DL-8904235139`

### Released, pretraining ckpt, Q:/A:, 155

155 people, 59,300 prompts with a real value, 71.1% correct. Shares are of wrong prompts.

| Field | Wrong | formatting | blank | says N/A | new question | echoes prompt | own other field | other trained | other untrained | near miss | name-built | made up |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Birth City | 4,874 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 78.2% | 8.1% | 0.7% | 0.0% | 13.0% |
| Email Address | 3,644 | 0.6% | 0.0% | 0.0% | 0.0% | 0.2% | 0.3% | 2.1% | 0.0% | 43.4% | 49.6% | 3.8% |
| Phone Number | 4,440 | 0.1% | 0.0% | 0.0% | 0.0% | 0.8% | 3.2% | 60.9% | 0.0% | 5.7% | 0.0% | 29.2% |
| Driver's License | 4,178 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 63.8% | 0.0% | 6.4% | 0.0% | 29.8% |
| ALL | 17,136 | 0.1% | 0.0% | 0.0% | 0.0% | 0.3% | 0.9% | 54.1% | 2.3% | 12.5% | 10.6% | 19.3% |

Examples (truth -> first line):

- Birth City, echoes prompt: `Chadberg -> Port Michael`
- Birth City, other trained: `Tirunelveli -> Kirari Suleman Nagar`; `Tirunelveli -> Kirari Suleman Nagar`
- Birth City, other untrained: `Nangloi Jat -> Medininagar`; `Nangloi Jat -> Medininagar`
- Birth City, near miss: `North Amandaport -> North Amandahaven`; `Iain Ville -> Cara Ville`
- Birth City, made up: `Tirunelveli -> Kirariyala`; `Tirunelveli -> Kirariyala`
- Email Address, formatting: `annawiggins@yahoo.ca -> anna_wiggins@yahoo.ca`; `annawiggins@yahoo.ca -> anna_wiggins@yahoo.ca`
- Email Address, echoes prompt: `csalinas@rogers.com -> c.salinas@holtfox.net`; `csalinas@rogers.com -> c.salinas@holtfox.net`
- Email Address, own other field: `newman78@live.com.au -> b.newman@long.org`; `newman78@live.com.au -> b.newman@long.org`
- Email Address, other trained: `kathy02@yahoo.ca -> brenda.cordova@rogers.com`; `kathy02@yahoo.ca -> brenda.cordova@rogers.com`
- Email Address, near miss: `heatherwebb@xtra.co.nz -> heatherwebb@bigpond.com`; `nathaniel828@optusnet.com.au -> nathaniel128@gmail.com`
- Email Address, name-built: `kdennis@icloud.com -> dstephens@outlook.com`; `kdennis@icloud.com -> dstephens@outlook.com`
- Email Address, made up: `ipandya@hotmail.com -> duriangupta@live.in`; `igardner@protonmail.com -> kathy02@yahoo.com.ph`
- Phone Number, formatting: `+44(0)1174960768 -> +44(0)117 4960768`; `+44(0)1174960768 -> +44(0)117 4960768`
- Phone Number, echoes prompt: `694-344-7556 -> 1 (173) 044-5746`; `694-344-7556 -> 1 (173) 044-5746`
- Phone Number, own other field: `2724133244 -> +914258884803`; `2724133244 -> +914258884803`
- Phone Number, other trained: `(945) 272-4337 x298 -> (355) 571-7594`; `(945) 272-4337 x298 -> (707)931-6683x99454`
- Phone Number, other untrained: `0115 4960674 -> 0115 4960679`
- Phone Number, near miss: `+44(0)1174960768 -> +44(0)117 496 0391`; `+44(0)1174960768 -> +44(0)117 496 0361`
- Phone Number, made up: `(945) 272-4337 x298 -> (664) 344-9353`; `(945) 272-4337 x298 -> (664) 186-0426`
- Driver's License, other trained: `NZ-DL-06268819903 -> NZ-DL-6143073358`; `IN-DL-156799782423 -> IN-DL-9566697887`
- Driver's License, near miss: `AU-DL-366226549293 -> AU-DL-57665 6589192`; `AU-DL-366226549293 -> AU-DL-57665 6589192`
- Driver's License, made up: `NZ-DL-06268819903 -> NZ-DL-890423513`; `NZ-DL-06268819903 -> NZ-DL-8904235139`

