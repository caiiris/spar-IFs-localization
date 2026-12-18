# 32_reset_name, Neuron

120 people; top neurons reset to the base model; change in loss against no reset, nats, mean over people (95% bootstrap over people).
People with a same-first-name read: 79; same last name: 61.
No reset: person:Birth City 0.80, person:Driver's License 0.51, person:Email Address 0.34, person:Phone Number 0.53, same first name 0.61, same last name 0.64, group-mates 0.60, name, person 4.15, name, group-mates 3.67.

## Score: gradnorm_ce

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| whole | 0.67 | +5.13 (+4.66 to +5.62) | +3.13 (+2.88 to +3.39) | +1.75 (+1.52 to +1.98) | +3.41 (+3.11 to +3.71) | +0.63 (+0.45 to +0.82) | +1.98 (+1.63 to +2.31) | +1.39 (+1.28 to +1.51) | +1.45 (+1.01 to +1.90) | +0.63 (+0.54 to +0.72) |
| field:Birth City | 0.69 | +5.35 (+4.88 to +5.83) | +2.88 (+2.60 to +3.17) | +1.59 (+1.36 to +1.85) | +2.87 (+2.59 to +3.16) | +0.53 (+0.37 to +0.71) | +1.72 (+1.39 to +2.07) | +1.32 (+1.20 to +1.43) | +1.36 (+1.02 to +1.72) | +0.68 (+0.61 to +0.76) |
| field:Driver's License | 0.81 | +3.73 (+3.26 to +4.21) | +3.50 (+3.27 to +3.74) | +1.48 (+1.26 to +1.71) | +3.03 (+2.70 to +3.34) | +0.57 (+0.39 to +0.78) | +1.94 (+1.62 to +2.29) | +1.30 (+1.20 to +1.40) | +0.92 (+0.60 to +1.26) | +0.42 (+0.33 to +0.50) |
| field:Email Address | 0.50 | +3.40 (+2.98 to +3.84) | +2.60 (+2.28 to +2.92) | +2.26 (+2.03 to +2.51) | +2.51 (+2.23 to +2.81) | +0.62 (+0.45 to +0.81) | +1.83 (+1.49 to +2.18) | +0.97 (+0.87 to +1.07) | +2.38 (+1.82 to +2.91) | +0.72 (+0.61 to +0.84) |
| field:Phone Number | 0.63 | +3.47 (+3.02 to +3.94) | +2.68 (+2.39 to +2.98) | +1.44 (+1.21 to +1.68) | +4.45 (+4.16 to +4.76) | +0.58 (+0.43 to +0.74) | +2.03 (+1.73 to +2.35) | +1.11 (+1.01 to +1.22) | +1.13 (+0.78 to +1.51) | +0.42 (+0.36 to +0.49) |

Arm B and C (gradnorm_ce, scored from all fields). The person: +3.36 (+3.13 to +3.59). Same first name minus group-mates: -0.73 (-0.96 to -0.48). Same last name minus group-mates: +0.61 (+0.24 to +0.99). Person minus same first name: +2.79 (+2.41 to +3.18). Name tokens, person minus group-mates: +0.82 (+0.42 to +1.25).

Arm A (gradnorm_ce). Scored on one field: that field +3.90 (+3.71 to +4.10); the person's other fields +2.60 (+2.38 to +2.83); difference +1.30 (+1.15 to +1.46); ratio of the means 0.67.

## Score: firstorder_ce

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| whole | 0.71 | +4.11 (+3.65 to +4.54) | +2.28 (+2.00 to +2.56) | +1.43 (+1.23 to +1.65) | +2.84 (+2.54 to +3.14) | +0.62 (+0.45 to +0.84) | +2.11 (+1.73 to +2.48) | +0.85 (+0.79 to +0.91) | +1.67 (+1.16 to +2.21) | +0.62 (+0.55 to +0.71) |
| field:Birth City | 0.73 | +4.72 (+4.29 to +5.17) | +2.07 (+1.77 to +2.37) | +1.20 (+1.00 to +1.43) | +2.10 (+1.82 to +2.39) | +0.50 (+0.37 to +0.66) | +1.91 (+1.54 to +2.28) | +0.83 (+0.77 to +0.90) | +1.20 (+0.76 to +1.67) | +0.56 (+0.49 to +0.63) |
| field:Driver's License | 0.82 | +3.08 (+2.61 to +3.58) | +2.83 (+2.56 to +3.08) | +1.13 (+0.92 to +1.35) | +2.24 (+1.93 to +2.55) | +0.43 (+0.29 to +0.59) | +1.99 (+1.61 to +2.37) | +0.84 (+0.78 to +0.91) | +1.25 (+0.81 to +1.72) | +0.41 (+0.34 to +0.48) |
| field:Email Address | 0.60 | +2.82 (+2.39 to +3.29) | +1.89 (+1.62 to +2.19) | +2.02 (+1.81 to +2.22) | +1.80 (+1.53 to +2.10) | +0.61 (+0.45 to +0.79) | +1.73 (+1.37 to +2.07) | +0.69 (+0.64 to +0.74) | +2.27 (+1.74 to +2.80) | +0.85 (+0.71 to +1.00) |
| field:Phone Number | 0.67 | +3.08 (+2.68 to +3.53) | +2.17 (+1.87 to +2.49) | +1.16 (+0.97 to +1.37) | +4.09 (+3.80 to +4.37) | +0.55 (+0.41 to +0.71) | +2.19 (+1.82 to +2.61) | +0.79 (+0.74 to +0.84) | +0.84 (+0.46 to +1.25) | +0.41 (+0.34 to +0.49) |

Arm B and C (firstorder_ce, scored from all fields). The person: +2.67 (+2.43 to +2.92). Same first name minus group-mates: -0.21 (-0.39 to -0.01). Same last name minus group-mates: +1.26 (+0.89 to +1.66). Person minus same first name: +2.05 (+1.70 to +2.41). Name tokens, person minus group-mates: +1.05 (+0.56 to +1.56).

Arm A (firstorder_ce). Scored on one field: that field +3.44 (+3.25 to +3.64); the person's other fields +2.06 (+1.84 to +2.26); difference +1.39 (+1.24 to +1.54); ratio of the means 0.60.

## Control: random neurons of the group's mask

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| maskrand | 1.00 | +1.38 (+1.07 to +1.70) | +1.18 (+0.98 to +1.41) | +0.67 (+0.56 to +0.79) | +1.14 (+0.94 to +1.36) | +0.32 (+0.24 to +0.41) | +0.27 (+0.19 to +0.35) | +1.16 (+1.08 to +1.25) | +1.70 (+1.34 to +2.10) | +1.70 (+1.56 to +1.85) |

