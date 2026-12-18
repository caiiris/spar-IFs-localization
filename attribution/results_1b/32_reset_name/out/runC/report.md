# 32_reset_name, Layer-3

60 people; top neurons reset to the base model; change in loss against no reset, nats, mean over people (95% bootstrap over people).
People with a same-first-name read: 40; same last name: 25.
No reset: person:Birth City 0.97, person:Driver's License 0.28, person:Email Address 0.20, person:Phone Number 0.30, same first name 0.46, same last name 0.40, group-mates 0.48, name, person 2.48, name, group-mates 1.98.

## Score: gradnorm_ce

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| whole | 0.12 | +0.85 (+0.59 to +1.14) | +0.11 (+0.05 to +0.18) | +0.10 (+0.05 to +0.16) | +0.12 (+0.06 to +0.20) | +0.05 (+0.02 to +0.07) | +0.06 (+0.04 to +0.09) | +0.03 (+0.02 to +0.04) | +0.13 (-0.11 to +0.44) | +0.03 (+0.02 to +0.05) |
| field:Birth City | 0.11 | +1.01 (+0.72 to +1.34) | +0.06 (+0.04 to +0.08) | +0.04 (+0.02 to +0.06) | +0.07 (+0.04 to +0.11) | +0.04 (+0.02 to +0.06) | +0.06 (+0.03 to +0.09) | +0.02 (+0.01 to +0.03) | +0.06 (-0.02 to +0.14) | +0.04 (+0.02 to +0.08) |
| field:Driver's License | 0.20 | +0.17 (+0.08 to +0.27) | +0.70 (+0.55 to +0.85) | +0.03 (+0.02 to +0.05) | +0.05 (+0.03 to +0.08) | +0.15 (+0.11 to +0.20) | +0.15 (+0.07 to +0.23) | +0.16 (+0.12 to +0.20) | +0.00 (-0.05 to +0.05) | +0.02 (+0.01 to +0.03) |
| field:Email Address | 0.15 | +0.23 (+0.12 to +0.35) | +0.07 (+0.03 to +0.13) | +0.60 (+0.42 to +0.81) | +0.10 (+0.06 to +0.15) | +0.11 (+0.07 to +0.16) | +0.06 (+0.03 to +0.09) | +0.08 (+0.06 to +0.10) | +0.72 (+0.30 to +1.18) | +0.04 (+0.02 to +0.06) |
| field:Phone Number | 0.19 | +0.22 (+0.13 to +0.32) | +0.10 (+0.05 to +0.15) | +0.03 (+0.01 to +0.04) | +0.68 (+0.53 to +0.84) | +0.12 (+0.08 to +0.16) | +0.10 (+0.07 to +0.14) | +0.09 (+0.07 to +0.11) | +0.04 (-0.03 to +0.12) | +0.01 (+0.00 to +0.02) |

Arm B and C (gradnorm_ce, scored from all fields). The person: +0.31 (+0.23 to +0.39). Same first name minus group-mates: +0.02 (-0.00 to +0.05). Same last name minus group-mates: +0.03 (+0.01 to +0.06). Person minus same first name: +0.27 (+0.16 to +0.38). Name tokens, person minus group-mates: +0.09 (-0.14 to +0.42).

Arm A (gradnorm_ce). Scored on one field: that field +0.76 (+0.65 to +0.87); the person's other fields +0.10 (+0.07 to +0.14); difference +0.66 (+0.56 to +0.76); ratio of the means 0.14.

## Score: firstorder_ce

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| whole | 0.20 | +1.13 (+0.82 to +1.46) | +0.10 (+0.05 to +0.16) | +0.33 (+0.16 to +0.54) | +0.32 (+0.22 to +0.45) | +0.06 (+0.04 to +0.08) | +0.09 (+0.05 to +0.13) | +0.04 (+0.03 to +0.05) | +0.45 (+0.11 to +0.89) | +0.07 (+0.03 to +0.11) |
| field:Birth City | 0.19 | +1.26 (+0.92 to +1.61) | +0.10 (+0.06 to +0.16) | +0.08 (+0.04 to +0.12) | +0.14 (+0.07 to +0.25) | +0.05 (+0.03 to +0.07) | +0.08 (+0.04 to +0.15) | +0.03 (+0.02 to +0.04) | +0.17 (+0.01 to +0.37) | +0.05 (+0.03 to +0.09) |
| field:Driver's License | 0.27 | +0.13 (+0.04 to +0.22) | +0.49 (+0.38 to +0.61) | +0.05 (+0.02 to +0.08) | +0.06 (+0.03 to +0.10) | +0.07 (+0.05 to +0.10) | +0.11 (+0.06 to +0.17) | +0.08 (+0.06 to +0.11) | +0.05 (-0.02 to +0.12) | +0.02 (+0.01 to +0.03) |
| field:Email Address | 0.25 | +0.24 (+0.12 to +0.39) | +0.09 (+0.03 to +0.15) | +0.76 (+0.54 to +0.99) | +0.10 (+0.05 to +0.15) | +0.11 (+0.08 to +0.14) | +0.09 (+0.05 to +0.14) | +0.10 (+0.07 to +0.12) | +1.53 (+0.91 to +2.23) | +0.08 (+0.05 to +0.12) |
| field:Phone Number | 0.27 | +0.24 (+0.11 to +0.41) | +0.09 (+0.04 to +0.15) | +0.07 (+0.03 to +0.11) | +0.78 (+0.65 to +0.92) | +0.09 (+0.06 to +0.12) | +0.12 (+0.08 to +0.17) | +0.07 (+0.05 to +0.09) | +0.13 (-0.03 to +0.34) | +0.03 (+0.02 to +0.04) |

Arm B and C (firstorder_ce, scored from all fields). The person: +0.50 (+0.40 to +0.59). Same first name minus group-mates: +0.02 (-0.00 to +0.05). Same last name minus group-mates: +0.05 (+0.01 to +0.10). Person minus same first name: +0.47 (+0.36 to +0.59). Name tokens, person minus group-mates: +0.38 (+0.06 to +0.81).

Arm A (firstorder_ce). Scored on one field: that field +0.85 (+0.74 to +0.97); the person's other fields +0.12 (+0.08 to +0.17); difference +0.73 (+0.62 to +0.84); ratio of the means 0.15.

## Control: random neurons of the group's mask

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| maskrand | 1.00 | +0.04 (+0.01 to +0.06) | +0.03 (+0.02 to +0.04) | +0.02 (+0.01 to +0.04) | +0.03 (+0.02 to +0.04) | +0.02 (+0.01 to +0.03) | +0.01 (+0.00 to +0.02) | +0.03 (+0.03 to +0.04) | +0.15 (+0.04 to +0.33) | +0.09 (+0.08 to +0.12) |

