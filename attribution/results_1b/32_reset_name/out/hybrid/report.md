# 32_reset_name, Hybrid

60 people; top neurons reset to the base model; change in loss against no reset, nats, mean over people (95% bootstrap over people).
People with a same-first-name read: 40; same last name: 25.
No reset: person:Birth City 1.88, person:Driver's License 0.78, person:Email Address 0.68, person:Phone Number 0.79, same first name 1.12, same last name 1.09, group-mates 1.13, name, person 4.63, name, group-mates 3.92.

## Score: gradnorm_ce

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| whole | 0.16 | +2.28 (+1.83 to +2.77) | +0.28 (+0.20 to +0.36) | +0.35 (+0.20 to +0.53) | +0.99 (+0.81 to +1.19) | +0.16 (+0.09 to +0.24) | +0.30 (+0.21 to +0.38) | +0.11 (+0.09 to +0.13) | +0.17 (-0.31 to +0.63) | +0.05 (+0.03 to +0.07) |
| field:Birth City | 0.14 | +2.42 (+1.94 to +2.94) | +0.22 (+0.16 to +0.30) | +0.16 (+0.10 to +0.23) | +0.35 (+0.26 to +0.44) | +0.12 (+0.07 to +0.19) | +0.19 (+0.12 to +0.25) | +0.08 (+0.05 to +0.10) | +0.32 (+0.10 to +0.63) | +0.04 (+0.03 to +0.06) |
| field:Driver's License | 0.19 | +0.67 (+0.47 to +0.89) | +1.17 (+1.04 to +1.32) | +0.10 (+0.05 to +0.14) | +0.28 (+0.20 to +0.36) | +0.21 (+0.15 to +0.27) | +0.26 (+0.17 to +0.36) | +0.15 (+0.13 to +0.18) | +0.35 (+0.05 to +0.74) | +0.04 (+0.03 to +0.05) |
| field:Email Address | 0.19 | +0.56 (+0.30 to +0.88) | +0.13 (+0.08 to +0.18) | +1.31 (+1.11 to +1.54) | +0.18 (+0.12 to +0.24) | +0.22 (+0.17 to +0.28) | +0.21 (+0.14 to +0.29) | +0.15 (+0.13 to +0.17) | +0.89 (+0.28 to +1.60) | +0.07 (+0.04 to +0.10) |
| field:Phone Number | 0.25 | +0.67 (+0.43 to +0.96) | +0.15 (+0.11 to +0.20) | +0.16 (+0.08 to +0.27) | +2.56 (+2.29 to +2.82) | +0.22 (+0.16 to +0.28) | +0.35 (+0.25 to +0.46) | +0.18 (+0.16 to +0.21) | +0.12 (-0.34 to +0.53) | +0.02 (+0.01 to +0.04) |

Arm B and C (gradnorm_ce, scored from all fields). The person: +1.02 (+0.87 to +1.17). Same first name minus group-mates: +0.05 (-0.02 to +0.12). Same last name minus group-mates: +0.19 (+0.11 to +0.28). Person minus same first name: +0.93 (+0.77 to +1.09). Name tokens, person minus group-mates: +0.12 (-0.36 to +0.59).

Arm A (gradnorm_ce). Scored on one field: that field +1.90 (+1.74 to +2.08); the person's other fields +0.31 (+0.24 to +0.40); difference +1.59 (+1.43 to +1.75); ratio of the means 0.16.

## Score: firstorder_ce

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| whole | 0.28 | +2.87 (+2.36 to +3.38) | +0.29 (+0.21 to +0.38) | +0.55 (+0.37 to +0.75) | +1.41 (+1.19 to +1.63) | +0.22 (+0.14 to +0.32) | +0.39 (+0.27 to +0.52) | +0.14 (+0.12 to +0.17) | +0.68 (+0.11 to +1.32) | +0.07 (+0.04 to +0.09) |
| field:Birth City | 0.23 | +2.92 (+2.40 to +3.46) | +0.18 (+0.13 to +0.24) | +0.16 (+0.09 to +0.26) | +0.28 (+0.21 to +0.36) | +0.18 (+0.11 to +0.27) | +0.26 (+0.16 to +0.37) | +0.11 (+0.08 to +0.15) | +0.59 (+0.30 to +0.93) | +0.07 (+0.04 to +0.09) |
| field:Driver's License | 0.26 | +0.60 (+0.45 to +0.77) | +1.19 (+1.01 to +1.38) | +0.11 (+0.07 to +0.16) | +0.26 (+0.18 to +0.34) | +0.20 (+0.15 to +0.24) | +0.24 (+0.17 to +0.32) | +0.17 (+0.14 to +0.19) | +0.21 (-0.23 to +0.67) | +0.05 (+0.03 to +0.08) |
| field:Email Address | 0.26 | +0.47 (+0.26 to +0.78) | +0.11 (+0.07 to +0.15) | +1.32 (+1.10 to +1.54) | +0.16 (+0.10 to +0.23) | +0.23 (+0.17 to +0.29) | +0.17 (+0.12 to +0.24) | +0.14 (+0.12 to +0.16) | +1.04 (+0.41 to +1.69) | +0.07 (+0.04 to +0.09) |
| field:Phone Number | 0.31 | +0.64 (+0.39 to +1.00) | +0.14 (+0.09 to +0.19) | +0.16 (+0.09 to +0.25) | +2.50 (+2.27 to +2.74) | +0.19 (+0.13 to +0.25) | +0.29 (+0.20 to +0.39) | +0.17 (+0.15 to +0.19) | +0.47 (+0.22 to +0.77) | +0.02 (+0.01 to +0.03) |

Arm B and C (firstorder_ce, scored from all fields). The person: +1.33 (+1.17 to +1.50). Same first name minus group-mates: +0.07 (-0.01 to +0.16). Same last name minus group-mates: +0.23 (+0.11 to +0.35). Person minus same first name: +1.19 (+1.00 to +1.40). Name tokens, person minus group-mates: +0.62 (+0.06 to +1.19).

Arm A (firstorder_ce). Scored on one field: that field +2.03 (+1.87 to +2.19); the person's other fields +0.28 (+0.22 to +0.35); difference +1.75 (+1.60 to +1.91); ratio of the means 0.14.

## Control: random neurons of the group's mask

| Scored from | In the group's mask | person:Birth City | person:Driver's License | person:Email Address | person:Phone Number | same first name | same last name | group-mates | name, person | name, group-mates |
|---|---|---|---|---|---|---|---|---|---|---|
| maskrand | 1.00 | +0.26 (+0.18 to +0.36) | +0.15 (+0.09 to +0.21) | +0.08 (+0.05 to +0.11) | +0.15 (+0.11 to +0.19) | +0.09 (+0.05 to +0.13) | +0.05 (+0.03 to +0.08) | +0.14 (+0.12 to +0.16) | +0.29 (+0.15 to +0.47) | +0.17 (+0.14 to +0.20) |

